"""Shelf reaches end to end: before/after classification, the versioned shelf event, zone validation, the
/metrics counters, and the synthetic eval's precision and recall gates for both reach paths."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_site_live import FakeDetector

from scs.contracts import Detection, Event, EventType, FrameRef, Track
from scs.site.config import Hours, Interaction, StoreConfig, StoreZone, check
from scs.site.eventlog import EventLog
from scs.site.hands import WIN, features
from scs.site.live import LiveService, tracker_factory
from scs.site.metrics import render
from scs.site.shelf import (
    MARGIN,
    MAX_WAIT,
    MOTION_SOURCE,
    SHELF_SCHEMA,
    MotionInteractionDetector,
    ShelfChange,
    align,
    classify,
    crop,
    zone_mask,
    zone_rect,
)
from scs.site.shelf_eval import ZONES, Truth, episodes, evaluate, hand_detector, score, sprite

# Measured on seed 7 (60 reaches per view, 640x360) and set just under it. The overhead box + motion path
# barely finds overhead reaches (it needs a top-down hand detector), so its recall floors are low on purpose
# and only stop it getting worse.
GATES = {
    "front": {
        "pose": {"pickup": (0.9, 0.9), "put_back": (0.9, 0.9), "touch": (0.9, 0.9)},
        "motion": {"pickup": (0.9, 0.9), "put_back": (0.9, 0.9), "touch": (0.85, 0.75)},
    },
    "overhead": {
        "pose": {"pickup": (0.95, 0.9), "put_back": (0.95, 0.9), "touch": (0.9, 0.9)},
        "motion": {"pickup": (0.9, 0.6), "put_back": (0.9, 0.6), "touch": (0.9, 0.8)},
        "motion_hand": {"pickup": (0.9, 0.8), "put_back": (0.9, 0.7), "touch": (0.95, 0.95)},
    },
    "overhead_linger": {  # shopper stays over the shelf 0-2 s after the reach
        "pose": {"pickup": (0.95, 0.9), "put_back": (0.95, 0.9), "touch": (0.9, 0.9)},
        "motion": {"pickup": (0.9, 0.5), "put_back": (0.9, 0.5), "touch": (0.7, 0.6)},
        "motion_hand": {"pickup": (0.9, 0.8), "put_back": (0.9, 0.8), "touch": (0.95, 0.85)},
    },
}


def shelf(products: list[bool], shift: int = 0) -> np.ndarray:
    rng = np.random.default_rng(1)
    img = np.full((80, 300, 3), 228, np.uint8)
    img[72:] = (90, 70, 50)
    for i, on in enumerate(products):
        if on:
            img[8:66, 6 + 48 * i : 46 + 48 * i] = sprite(rng, 40, 58)
    return np.roll(img, shift, axis=(0, 1))


def test_a_removed_product_is_a_pickup_an_added_one_a_put_back_and_nothing_a_touch() -> None:
    full, gap = shelf([True] * 6), shelf([True, True, False, True, True, True])
    assert classify(full, gap)[0] == "pickup"
    assert classify(gap, full)[0] == "put_back"
    assert classify(full, full.copy())[0] == "touch"
    action, conf, changed = classify(full, gap)
    assert 0.5 <= conf <= 1 and changed > 0.05


def test_a_camera_nudge_alone_is_not_a_moved_product() -> None:
    full = shelf([True] * 6)
    big = np.pad(full, ((16, 16), (16, 16), (0, 0)), mode="edge")
    assert classify(big, np.roll(big, 2, axis=(0, 1)), margin=16)[0] == "touch"


def test_a_closed_reach_becomes_a_versioned_shelf_event_after_the_zone_settles() -> None:
    z = ZONES[0]
    change = ShelfChange("store-x", "cam", ZONES, zones_version=4)
    img = np.full((360, 640, 3), 228, np.uint8)
    reach = Event(
        event_id="e1",
        type=EventType.SHELF_INTERACTION,
        camera_id="cam",
        ts=1.0,
        track_id=7,
        zone_id=z.id,
        confidence=0.9,
        source="t",
        data={"t_end": 2.0, "kind": "pickup_candidate"},
    )
    for _ in range(6):
        change.update(img, set(), [])
    assert change.update(img, {z.id}, []) == []
    assert change.update(img, set(), [reach]) == [] and change.update(img, set(), []) == []
    (out,) = change.update(img, set(), [])
    ev = out.data["shelf_event"]
    assert ev["schema_"] == SHELF_SCHEMA and ev["zones_version"] == 4 and ev["track_id"] == 7
    assert (
        ev["type"] == "touch"
        and out.data["action"] == "touch"
        and ev["t_start"] == 1.0
        and ev["t_end"] == 2.0
    )
    assert set(ev) >= {"store", "camera", "zone", "t_start", "t_end", "type", "conf"}


def test_zone_versions_and_broken_polygons_are_validated(cfg: StoreConfig) -> None:
    cam = cfg.cameras[0]
    bow = StoreZone(id="bow", type="shelf", polygon=[(0.1, 0.1), (0.5, 0.5), (0.5, 0.1), (0.1, 0.5)])
    flat = StoreZone(id="flat", type="shelf", polygon=[(0.1, 0.1), (0.2, 0.2), (0.3, 0.3)])
    bad = cfg.model_copy(update={"cameras": [cam.model_copy(update={"zones": [*cam.zones, bow, flat]})]})
    issues = check(bad)
    assert any("zone bow has a self-intersecting" in i for i in issues)
    assert any("zone flat has a self-intersecting or degenerate" in i for i in issues)
    assert not any("self-intersecting" in i for i in check(cfg)) and cam.zones_version == 1


def test_metrics_count_shelf_events_by_type_and_show_zero_types() -> None:
    snap = {
        "store_id": "s",
        "healthy": 1,
        "alerts": [],
        "live_snapshot_age_s": None,
        "cameras": [],
        "disk": {"used_pct": 1, "free_gb": 1, "evict_above_pct": 90},
        "clips": {},
        "clock": {"ntp_offset_s": 0, "ntp_synced": True},
        "upload": {"backend": "off"},
        "shelf_events": {"pickup": 3},
    }
    text = render(snap)
    assert 'scs_shelf_events_total{store="s",type="pickup"} 3' in text
    assert 'scs_shelf_events_total{store="s",type="touch"} 0' in text


@pytest.fixture(scope="module", params=["front", "overhead", "overhead_linger"])
def report(request: pytest.FixtureRequest) -> dict:
    return evaluate(seed=7, n=60, view=request.param)


@pytest.mark.parametrize("path", ["pose", "motion", "motion_hand"])
def test_synthetic_eval_meets_its_precision_and_recall_gates(report: dict, path: str) -> None:
    view = report["view"]
    if path not in GATES[view]:
        pytest.skip(f"{path} is only evaluated on overhead views")
    for action, (p_min, r_min) in GATES[view][path].items():
        got = report[path]["by_type"][action]
        print(
            f"SHELF {view} {path} {action} precision={got['precision']} recall={got['recall']} "
            f"({got['n_pred']} predicted, {got['n_truth']} true) {report[path]['ms_per_frame']} ms/frame"
        )
        assert got["precision"] >= p_min and got["recall"] >= r_min, (view, path, action, got)
    assert report[path]["ms_per_frame"] < 20


def test_alignment_finds_a_large_nudge_coarse_to_fine() -> None:
    a = cv2.GaussianBlur(
        cv2.cvtColor(shelf([True, False, True, True, False, True]), cv2.COLOR_BGR2GRAY), (5, 5), 0
    )
    assert align(a.astype(np.float32), np.roll(a, (-5, 7), (0, 1)).astype(np.float32)) == (7, -5)


def test_classification_runs_off_the_loop_and_drains_on_flush() -> None:
    z = ZONES[0]
    with ThreadPoolExecutor(1) as pool:
        change = ShelfChange("store-x", "cam", ZONES, pool=pool)
        img = np.full((360, 640, 3), 228, np.uint8)
        reach = Event(
            event_id="e1",
            type=EventType.SHELF_INTERACTION,
            camera_id="cam",
            ts=1.0,
            track_id=7,
            zone_id=z.id,
            confidence=0.9,
            source="t",
            data={"t_end": 2.0},
        )
        for _ in range(6):
            change.update(img, set(), [])
        change.update(img, {z.id}, [])
        events = []  # the pool may finish before flush, in which case update hands the event out instead
        for i in range(4):
            events += change.update(img, set(), [reach] if i == 0 else [])
        (out,) = events + change.flush()
    assert out.data["action"] == "touch" and out.data["shelf_event"]["track_id"] == 7


def test_shelf_totals_survive_pruning(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "e.sqlite")
    ev = Event(
        event_id="e1",
        type=EventType.ITEM_PICKUP,
        camera_id="cam",
        ts=1.0,
        source="t",
        data={"action": "pickup"},
    )
    log.add([ev, ev.model_copy(update={"event_id": "e2", "ts": 5.0})])
    log.add([ev])  # a replay of a stored event is not a second pickup
    log.prune(events_before=10.0)
    assert log.shelf_counts() == {"pickup": 2}
    log.close()
    assert EventLog(tmp_path / "e.sqlite").shelf_counts() == {"pickup": 2}


def test_opening_hours_default_to_24_7_and_wrap_midnight() -> None:
    assert all(Hours().is_open(h, 30) for h in range(24))
    day, night = Hours(open="08:00", close="23:00"), Hours(open="22:00", close="06:00")
    assert day.is_open(8, 0) and not day.is_open(23, 0) and not day.is_open(3, 0)
    assert night.is_open(23, 0) and night.is_open(5, 59) and not night.is_open(12, 0)


def reach_event(zone: str) -> Event:
    return Event(
        event_id="e1",
        type=EventType.SHELF_INTERACTION,
        camera_id="cam",
        ts=1.0,
        track_id=7,
        zone_id=zone,
        confidence=0.9,
        source="t",
        data={"t_end": 2.0},
    )


def test_glare_and_a_lighting_step_alone_are_not_a_moved_product() -> None:
    before = shelf([True, True, False, True, True, True])
    yy, xx = np.mgrid[0:80, 0:300]
    glare = 60 * np.exp(-((xx - 150) ** 2 + (yy - 40) ** 2) / (2 * 22.0**2))[..., None]
    lit = np.clip(before.astype(np.float32) * 1.1 + glare, 0, 255).astype(np.uint8)
    assert classify(before, lit)[0] == "touch"


@pytest.mark.parametrize(("gain", "step"), [(1.3, -20), (1.5, -40)])
def test_a_contrast_change_with_glare_alone_is_not_a_moved_product_but_a_moved_one_still_is(
    gain: float, step: int
) -> None:
    yy, xx = np.mgrid[0:80, 0:300]
    glare = 60 * np.exp(-((xx - 40) ** 2 + (yy - 60) ** 2) / (2 * 22.0**2))[..., None]

    def lit(img: np.ndarray) -> np.ndarray:
        return np.clip((img.astype(np.float32) - 128) * gain + 128 + step + glare, 0, 255).astype(np.uint8)

    before = shelf([True, True, False, True, True, True])
    assert classify(before, lit(before))[0] == "touch"
    assert classify(before, lit(shelf([True] * 6)))[0] == "put_back"


@pytest.mark.parametrize("cx", [150, 60])  # the blob over a product face, and over the shelf end
def test_a_local_glare_blob_alone_is_not_a_moved_product_but_a_moved_one_under_it_still_is(cx: int) -> None:
    yy, xx = np.mgrid[0:80, 0:300]
    glare = 90 * np.exp(-((xx - cx) ** 2 + (yy - 60) ** 2) / (2 * 22.0**2))[..., None]

    def glared(img: np.ndarray) -> np.ndarray:
        return np.clip(img.astype(np.float32) + glare, 0, 255).astype(np.uint8)

    before = shelf([True, True, False, True, True, True])
    assert classify(before, glared(before))[0] == "touch"
    assert classify(before, glared(shelf([True] * 6)))[0] == "put_back"


def test_an_additive_lighting_step_alone_is_not_a_moved_product() -> None:
    # the 231.7 s pair: every level dropped by about 29 on a shelf whose levels span dark to bright
    rng = np.random.default_rng(1)
    before = np.full((80, 300, 3), 100, np.uint8)
    before[72:] = (90, 70, 50)
    for i in range(6):
        before[8:66, 6 + 48 * i : 46 + 48 * i] = sprite(rng, 40, 58)
    darker = np.clip(before.astype(np.int16) - 29, 0, 255).astype(np.uint8)
    assert classify(before, darker)[0] == "touch"


def test_a_reach_waits_for_the_zone_to_clear_of_people_and_is_dropped_if_it_never_does() -> None:
    z = ZONES[0]
    img = np.full((360, 640, 3), 228, np.uint8)
    for stays, expect in ((8, 1), (MAX_WAIT + 10, 0)):
        change = ShelfChange("store-x", "cam", ZONES)
        for _ in range(6):
            change.update(img, set(), [])
        change.update(img, {z.id}, [reach_event(z.id)])
        out = []
        for _ in range(stays):  # a shopper's shoulders keep covering the zone
            out += change.update(img, set(), [], occluded={z.id})
        for _ in range(6):
            out += change.update(img, set(), [])
        assert len(out) == expect
        assert change.dropped == ({(z.id, "never_cleared"): 1} if expect == 0 else {})


def test_a_reach_whose_zone_never_clears_goes_out_unclassified_when_asked() -> None:
    z = ZONES[0]
    img = np.full((360, 640, 3), 228, np.uint8)
    change = ShelfChange("store-x", "cam", ZONES, emit_never_cleared=True)
    for _ in range(6):
        change.update(img, set(), [])
    change.update(img, {z.id}, [reach_event(z.id)])
    out = []
    for _ in range(MAX_WAIT + 10):
        out += change.update(img, set(), [], occluded={z.id})
    for _ in range(6):
        out += change.update(img, set(), [])
    (e,) = out
    assert e.zone_id == z.id and e.data["action"] is None and e.data["shelf_event"] is None
    assert e.data["unclassified"] == "never_cleared"
    assert change.dropped == {(z.id, "never_cleared_emitted"): 1}, "counted apart from the dropped ones"


def test_the_never_cleared_observer_sees_the_dropped_reach_and_changes_nothing_emitted() -> None:
    z = ZONES[0]
    img = np.full((360, 640, 3), 228, np.uint8)
    seen: list[tuple[str, int]] = []

    def run(observer) -> tuple[list, dict]:
        change = ShelfChange("store-x", "cam", ZONES, on_never_cleared=observer)
        for _ in range(6):
            change.update(img, set(), [])
        change.update(img, {z.id}, [reach_event(z.id)])
        out = []
        for _ in range(MAX_WAIT + 10):
            out += change.update(img, set(), [], occluded={z.id})
        return out, change.dropped

    base = run(None)
    watched = run(lambda e, frame, people, zone, crops: seen.append((e.event_id, frame.shape[0])))
    assert seen == [("e1", 360)] and watched == base == ([], {(z.id, "never_cleared"): 1})


def test_a_reach_with_no_clean_view_from_before_it_is_dropped_not_guessed() -> None:
    z = ZONES[0]
    img = np.full((360, 640, 3), 228, np.uint8)
    change = ShelfChange("store-x", "cam", ZONES)
    out = change.update(img, {z.id}, [reach_event(z.id)])  # the zone was never seen quiet
    for _ in range(6):
        out += change.update(img, set(), [])
    assert out == [] and change.dropped == {(z.id, "no_before_view"): 1}


def test_unresolved_reaches_reach_metrics_by_camera_zone_and_reason(cfg: StoreConfig, tmp_path) -> None:
    svc = LiveService(cfg, FakeDetector(), tracker_factory(cfg), None, EventLog(cfg.store_dir / "e.sqlite"))
    cam = next(iter(svc.cams.values()))
    cam.change.drop("s1", "never_cleared")
    snap = svc.snapshot()
    assert snap["shelf_unresolved"] == [
        {"camera": cam.cam.camera_id, "zone": "s1", "reason": "never_cleared", "count": 1}
    ]
    text = render(
        {
            "store_id": "s",
            "healthy": 1,
            "alerts": [],
            "live_snapshot_age_s": None,
            "disk": {"used_pct": 1, "free_gb": 1, "evict_above_pct": 90},
            "clock": {"ntp_offset_s": 0, "ntp_synced": True},
            "cameras": [],
            "clips": {},
            "upload": {"backend": "off"},
            "shelf_unresolved": snap["shelf_unresolved"],
        }
    )
    label = 'camera="' + cam.cam.camera_id + '",zone="s1",reason="never_cleared"'
    assert "scs_shelf_unresolved_total{" in text and label in text


def test_the_hand_detector_finds_the_drawn_hand_in_an_unseen_overhead_scene() -> None:
    frames, _ = episodes(7, 4, "overhead")
    det = hand_detector()
    close = total = 0
    for k, (ts, img, box, kps) in enumerate(frames):
        if box is None or np.hypot(kps[9][0] - kps[8][0], kps[9][1] - kps[8][1]) <= 1:
            continue
        ref = FrameRef(camera_id="c", epoch=0, seq=k, frame_idx=k, ts=ts, width=640, height=360)
        hands = [d for d in det.detect([(ref, img)], [[box]])[0] if d.cls == "hand"]
        total += 1
        if hands:
            b = max(hands, key=lambda d: d.score).bbox
            close += np.hypot((b[0] + b[2]) / 2 - kps[9][0], (b[1] + b[3]) / 2 - kps[9][1]) < 16
    assert total and close / total >= 0.7


def test_hand_features_are_bit_identical_whether_converted_per_patch_or_once_per_crop() -> None:
    crop = np.random.default_rng(3).integers(0, 255, (96, 128, 3), dtype=np.uint8)
    spots = [(0, 0), (8, 8), (40, 24), (96, 64)]
    patches = np.asarray([crop[y : y + WIN, x : x + WIN] for x, y in spots])
    hog = cv2.HOGDescriptor((WIN, WIN), (16, 16), (8, 8), (8, 8), 9)
    ref = []  # the original per-patch implementation
    for p in patches:
        hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
        thumb = cv2.resize(hsv[:, :, :2], (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ref.append(
            np.concatenate(
                [
                    np.asarray(hog.compute(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)), np.float32).ravel(),
                    thumb.ravel(),
                ]
            )
        )
    hsv_crop, gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    once = features(
        patches,
        np.asarray([hsv_crop[y : y + WIN, x : x + WIN] for x, y in spots]),
        np.asarray([gray_crop[y : y + WIN, x : x + WIN] for x, y in spots]),
    )
    assert np.array_equal(features(patches), np.asarray(ref, np.float32))
    assert np.array_equal(once, np.asarray(ref, np.float32))


class StubHands:
    """A hand detector that sees one hand at a fixed pixel while its person box is searched."""

    def __init__(self, at: tuple[int, int] | None) -> None:
        self.at = at

    def detect(self, batch, regions=None):  # noqa: ANN001, ANN201
        return [
            [Detection(frame=ref, bbox=(*self.at, self.at[0] + 32, self.at[1] + 32), score=0.9, cls="hand")]
            if self.at and regions and regions[k]
            else []
            for k, (ref, _) in enumerate(batch)
        ]


@pytest.mark.parametrize(("hand_at", "events"), [((180, 70), 1), (None, 0)])
def test_a_short_put_back_with_a_detected_hand_emits_an_event_without_a_second_motion_frame(
    hand_at: tuple[int, int] | None, events: int
) -> None:
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=StubHands(hand_at))  # type: ignore[arg-type]
    img, found = np.full((360, 640, 3), 228, np.uint8), []
    for k in range(10):
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k / 10, width=640, height=360)
        here = 2 <= k <= 5  # the shopper's box covers the shelf for four frames
        if k == 3:  # the product the hand puts back: the only frame with motion in the zone
            img[60:100, 100:160] = 40
        tracks = [Track(frame=ref, track_id=1, bbox=(150, 60, 350, 200), score=0.9)] if here else []
        found += det.update(ref, img.copy(), tracks)
    assert len(found) == events and all(e.zone_id == "s1" for e in found)


@pytest.mark.parametrize(
    ("dt", "frames_held", "events"),
    [(0.1, 6, 1), (0.1, 4, 1), (0.1, 3, 0), (0.2, 3, 1), (0.2, 2, 1), (0.2, 1, 0)],
)
def test_a_hand_held_in_the_zone_is_a_reach_with_no_motion_but_a_brief_pass_is_not(
    dt: float, frames_held: int, events: int
) -> None:
    """A held hand makes a touch after 0.4 s whatever the frame gap: 4 frames at 10 fps, 2 at 5 fps."""
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=StubHands((180, 70)))  # type: ignore[arg-type]
    img, found = np.full((360, 640, 3), 228, np.uint8), []
    for k in range(14):
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k * dt, width=640, height=360)
        tracks = [Track(frame=ref, track_id=1, bbox=(150, 60, 350, 200), score=0.9)]
        found += det.update(ref, img.copy(), tracks if 2 <= k < 2 + frames_held else [])
    assert len(found) == events and all(e.zone_id == "s1" for e in found)


@pytest.mark.parametrize(("hand_at", "events"), [((33, 70), 1), ((29, 70), 0)])
def test_a_hand_just_outside_the_zone_edge_counts_as_inside_but_a_hand_further_out_does_not(
    hand_at: tuple[int, int], events: int
) -> None:
    # s1 starts at x = 51 px; the hand centre is at hand_at + 16, so 2 px and 6 px left of the edge
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=StubHands(hand_at))  # type: ignore[arg-type]
    img, found = np.full((360, 640, 3), 228, np.uint8), []
    for k in range(14):
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k / 10, width=640, height=360)
        tracks = [Track(frame=ref, track_id=1, bbox=(20, 60, 350, 200), score=0.9)] if 2 <= k < 8 else []
        found += det.update(ref, img.copy(), tracks)
    assert len(found) == events and all(e.zone_id == "s1" for e in found)


def test_reaches_flushed_at_the_end_of_the_stream_are_counted_apart_and_not_scored() -> None:
    truth = [Truth("s1", 1.0, 1.5, "pickup")]
    pickup = Event(
        event_id="e1",
        type=EventType.SHELF_INTERACTION,
        camera_id="cam",
        ts=1.0,
        track_id=1,
        zone_id="s1",
        confidence=0.9,
        source="test",
        data={"action": "pickup", "t_end": 1.5},
    )
    flushed = pickup.model_copy(update={"event_id": "e2", "data": {"action": None, "t_end": 1.5}})
    assert score([pickup, flushed], truth) == score([pickup], truth)
    linger = evaluate(seed=7, n=60, view="overhead_linger")["motion_hand"]
    assert linger["unclassified_at_end_of_stream"] == 1  # the last reach is still open when the stream ends


@pytest.mark.parametrize(("dt", "quiet_frames"), [(0.1, 3), (0.2, 2)])
def test_a_reach_settles_after_the_same_span_of_seconds_at_any_frame_rate(
    dt: float, quiet_frames: int
) -> None:
    z = ZONES[0]
    change = ShelfChange("store-x", "cam", ZONES)
    img, k, out = np.full((360, 640, 3), 228, np.uint8), 0, []
    for busy, closed in [(set(), [])] * 6 + [({z.id}, []), (set(), [reach_event(z.id)])] + [(set(), [])] * 4:
        out.append(change.update(img, busy, closed, ts=k * dt))
        k += 1
    first = next(i for i, events in enumerate(out) if events) - 7  # frames after the reach closed
    assert first + 1 == quiet_frames


class MovingHands(StubHands):
    """A stub hand detector whose hand sits at the pixel for the current frame."""

    def __init__(self, path: list[tuple[int, int]]) -> None:
        super().__init__(None)
        self.path, self.k = path, -1

    def detect(self, batch, regions=None):  # noqa: ANN001, ANN201
        self.k += 1
        self.at = self.path[min(self.k, len(self.path) - 1)]
        return super().detect(batch, regions)


def _jump_trial(frames_present: int = 11) -> tuple[list[int | None], list[Event], MotionInteractionDetector]:
    """A shopper over s1 whose detected hand sits inside (centre x 336) and then just outside it (376);
    returns the hand's x in px after each frame, the reach events and the detector."""
    path = [(320, 70)] * 4 + [(360, 70)] * 16
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=MovingHands(path))  # type: ignore[arg-type]
    xs: list[int | None] = []
    found: list[Event] = []
    for k in range(20):
        img = np.full((360, 640, 3), 228, np.uint8)
        img[100:140, 60 + 3 * k : 100 + 3 * k] = 40  # motion in the person box, so every frame is scanned
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k / 10, width=640, height=360)
        here = 2 <= k < 2 + frames_present
        tracks = [Track(frame=ref, track_id=1, bbox=(20, 60, 560, 200), score=0.9)] if here else []
        found += det.update(ref, img, tracks)
        xs.append(None if det.hand.get(1) is None else round(det.hand[1][0] * 640))
    return xs, found, det


@pytest.mark.parametrize(
    ("wrist", "hand_x"), [({1: (336 / 640, 70 / 360)}, 336), ({1: None}, None), (None, 516)]
)  # the stub draws its hand 16 px right of the path point
def test_a_pose_wrist_is_the_hand_where_given_none_clears_it_and_the_detector_is_the_fallback(
    wrist, hand_x
) -> None:
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=MovingHands([(500, 70)] * 20))  # type: ignore[arg-type]
    for k in range(10):
        img = np.full((360, 640, 3), 228, np.uint8)
        img[100:140, 60 + 3 * k : 100 + 3 * k] = 40
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k / 10, width=640, height=360)
        det.update(ref, img, [Track(frame=ref, track_id=1, bbox=(20, 60, 560, 200), score=0.9)], wrist)
    assert (None if 1 not in det.hand else round(det.hand[1][0] * 640)) == hand_x


def test_a_long_stretch_of_motion_in_a_zone_is_a_reach_though_the_hand_was_never_seen_inside() -> None:
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=MovingHands([(500, 70)] * 40))  # type: ignore[arg-type]
    found: list[Event] = []
    for k in range(30):
        img = np.full((360, 640, 3), 228, np.uint8)
        img[60:130, 60 + 8 * k : 120 + 8 * k] = 40  # something keeps moving in the zone
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k / 10, width=640, height=360)
        tracks = [Track(frame=ref, track_id=1, bbox=(20, 60, 560, 200), score=0.9)] if 2 <= k < 16 else []
        found += det.update(ref, img, tracks)
    assert len(found) == 1
    assert found[0].data["needs_change"]  # weak: only an item change in the shelf crop keeps it


def test_a_hand_jumping_out_of_the_zone_mid_reach_keeps_its_previous_position() -> None:
    xs, _, det = _jump_trial()
    assert set(xs[2:13]) == {336}
    assert det.reach["s1"].inside == 0  # the reach has closed and been reset


def test_a_reach_whose_hand_jumped_out_still_closes_once_the_shopper_leaves() -> None:
    _, found, det = _jump_trial()
    assert len(found) == 1 and found[0].zone_id == "s1"
    assert not det.reach["s1"].frames


def test_a_hand_that_really_leaves_the_zone_and_the_shopper_who_follows_close_the_reach_once() -> None:
    # the shopper's box leaves s1 as well, so the reach ends; it must not be held open by the kept position
    path = [(320, 70)] * 4 + [(360, 70)] * 16
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=MovingHands(path))  # type: ignore[arg-type]
    found: list[Event] = []
    for k in range(20):
        img = np.full((360, 640, 3), 228, np.uint8)
        img[100:140, 60 + 3 * k : 100 + 3 * k] = 40
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k / 10, width=640, height=360)
        box = (20, 60, 560, 200) if k < 8 else (380, 60, 620, 200)  # the shopper moves off the shelf
        # once the still hand has been inside long enough (5 frames) for the reach to count
        tracks = [Track(frame=ref, track_id=1, bbox=box, score=0.9)] if 2 <= k < 16 else []
        found += det.update(ref, img, tracks)
    assert len(found) == 1 and found[0].zone_id == "s1" and not det.reach["s1"].frames


def _shelf_frame(products: list[bool]) -> np.ndarray:
    img = np.full((360, 640, 3), 228, np.uint8)
    x0, y0, _, y1 = zone_rect(ZONES[0], 640, 360)
    view = shelf(products)
    img[y0:y1, x0 : x0 + view.shape[1]] = cv2.resize(view, (view.shape[1], y1 - y0))
    return img


def _back_to_back(steps: list[tuple[list[bool], int, int, int]], dt: float) -> tuple[list[str], dict]:
    """Runs ShelfChange on s1 over (products, busy, reach closed, frames) steps; returns actions and drops."""
    z = ZONES[0].id
    change, actions, k = ShelfChange("store-x", "cam", ZONES), [], 0
    for products, busy, closed, n in steps:
        for _ in range(n):
            out = change.update(
                _shelf_frame(products), {z} if busy else set(), [reach_event(z)] if closed else [], ts=k * dt
            )
            actions += [e.data["action"] for e in out]
            closed, k = 0, k + 1
    return actions, change.dropped


FULL, ONE_GONE, TWO_GONE = [True] * 6, [False] + [True] * 5, [False, False] + [True] * 4


@pytest.mark.parametrize("dt", [0.1, 0.2])
def test_a_reach_right_after_the_previous_one_settled_still_gets_a_before_view(dt: float) -> None:
    steps = [
        (FULL, 0, 0, 8), (FULL, 1, 0, 4), (ONE_GONE, 0, 1, 1), (ONE_GONE, 0, 0, 1),
        (ONE_GONE, 1, 0, 4), (TWO_GONE, 0, 1, 1), (TWO_GONE, 0, 0, 4),
    ]  # fmt: skip
    assert _back_to_back(steps, dt) == (["pickup", "pickup"], {})


@pytest.mark.parametrize("dt", [0.1, 0.2])
def test_a_reach_that_begins_while_the_previous_one_settles_gets_the_view_between_them(dt: float) -> None:
    steps = [
        (FULL, 0, 0, 8), (FULL, 1, 0, 4), (ONE_GONE, 0, 1, 1),
        (ONE_GONE, 1, 0, 4), (TWO_GONE, 0, 1, 1), (TWO_GONE, 0, 0, 4),
    ]  # fmt: skip
    assert _back_to_back(steps, dt) == (["pickup", "pickup"], {})


@pytest.mark.parametrize("dt", [0.1, 0.2])
def test_a_back_to_back_reach_that_moved_no_item_is_not_reported_as_a_touch(dt: float) -> None:
    steps = [
        (FULL, 0, 0, 8), (FULL, 1, 0, 4), (ONE_GONE, 0, 1, 1), (ONE_GONE, 0, 0, 1),
        (ONE_GONE, 1, 0, 4), (ONE_GONE, 0, 1, 1), (ONE_GONE, 0, 0, 4),
    ]  # fmt: skip
    assert _back_to_back(steps, dt) == (["pickup"], {("s1", "weak_touch"): 1})


def _rescued_touch(gap_s: float, dt: float) -> tuple[list[str], dict]:
    """A pickup on s1, then a later no-change reach whose before-view is the kept quiet crop;
    gap_s is how long after the pickup's reach ended the later reach began."""
    z = ZONES[0].id
    change, actions, k = ShelfChange("store-x", "cam", ZONES), [], 0

    def reach(ts: float, t_end: float) -> Event:
        return reach_event(z).model_copy(update={"ts": ts, "data": {"t_end": t_end}})

    steps = [
        (FULL, 0, None, 8), (FULL, 1, None, 4), (ONE_GONE, 0, reach(1.0, 2.0), 1), (ONE_GONE, 0, None, 1),
        (ONE_GONE, 1, None, 4), (ONE_GONE, 0, reach(2.0 + gap_s, 3.0 + gap_s), 1), (ONE_GONE, 0, None, 4),
    ]  # fmt: skip
    for products, busy, closed, n in steps:
        for _ in range(n):
            busy_set = {z} if busy else set()
            out = change.update(_shelf_frame(products), busy_set, [closed] if closed else [], ts=k * dt)
            actions += [e.data["action"] for e in out]
            closed, k = None, k + 1
    return actions, change.dropped


@pytest.mark.parametrize("dt", [0.1, 0.2])
def test_a_rescued_reach_after_a_separate_visit_that_moved_no_item_is_a_touch(dt: float) -> None:
    assert _rescued_touch(1.8, dt) == (["pickup", "touch"], {})


@pytest.mark.parametrize("dt", [0.1, 0.2])
def test_a_rescued_reach_right_after_the_previous_one_that_moved_no_item_is_not_a_touch(dt: float) -> None:
    assert _rescued_touch(0.4, dt) == (["pickup"], {("s1", "weak_touch"): 1})


class TwoHands(StubHands):
    """A detector that sees a blob scoring 0.9 at (blob_x, 70) and a hand by the shelf at (180, 70)."""

    def __init__(self, blob_x: int, near_score: float) -> None:
        super().__init__(None)
        self.blob_x, self.near_score = blob_x, near_score

    def detect(self, batch, regions=None):  # noqa: ANN001, ANN201
        return [
            [
                Detection(frame=ref, bbox=(self.blob_x, 70, self.blob_x + 32, 102), score=0.9, cls="hand"),
                Detection(frame=ref, bbox=(180, 70, 212, 102), score=self.near_score, cls="hand"),
            ]
            for ref, _ in batch
        ]


def _walk(det: MotionInteractionDetector, frames: int, speed: int) -> list[Event]:
    """A person box (140 px tall) sliding speed px a frame beside the s1 shelf, then gone."""
    img, found = np.full((360, 640, 3), 228, np.uint8), []
    for k in range(frames + 4):
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k / 10, width=640, height=360)
        x = 20 + speed * k
        img[150:190, 100 + 10 * k : 140 + 10 * k] = 40 * (k % 2)  # something moves in the box: it is scanned
        tracks = [Track(frame=ref, track_id=1, bbox=(x, 60, x + 540, 200), score=0.9)] if k < frames else []
        found += det.update(ref, img.copy(), tracks)
    return found


@pytest.mark.parametrize(
    ("blob_x", "near_score", "speed", "hand_x"),
    [
        (400, 0.8, 20, 196),  # a head far from the shelf scores a little higher: the hand at the shelf wins
        (400, 0.5, 20, 416),  # but not a weak one
        (366, 0.8, 20, 382),  # a best hand already at the shelf edge stays
        (400, 0.8, 0, 416),  # and so does one on a person who is standing still
    ],
)
def test_a_near_best_hand_at_the_shelf_replaces_a_best_off_it_only_for_a_person_who_moves(
    blob_x: int, near_score: float, speed: int, hand_x: int
) -> None:
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=TwoHands(blob_x, near_score))  # type: ignore[arg-type]
    _walk(det, 8, speed)
    assert round(det.hand[1][0] * 640) == hand_x


def test_an_idle_person_by_a_shelf_with_a_stray_hand_in_it_is_not_a_touch() -> None:
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=TwoHands(400, 0.8))  # type: ignore[arg-type]
    assert _walk(det, 12, 0) == []


def test_a_new_person_under_the_same_track_id_has_not_moved_just_by_arriving() -> None:
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=TwoHands(400, 0.8))  # type: ignore[arg-type]
    img = np.full((360, 640, 3), 228, np.uint8)
    for k in range(8):
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k / 10, width=640, height=360)
        x0, x1, y1 = (
            (20 + 20 * k, 560 + 20 * k, 200) if k < 4 else (150, 400, 110)
        )  # a walker, then someone idle
        track = Track(frame=ref, track_id=1, bbox=(x0, 60, x1, y1), score=0.9)
        det.update(ref, img.copy(), [track])
    assert not det._moved(track)


def test_a_hand_that_stays_out_of_the_zone_ends_the_reach_even_while_the_shopper_lingers() -> None:
    path = [(180, 70)] * 6 + [(400, 70)] * 12 + [(180, 70)] * 6
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=MovingHands(path))  # type: ignore[arg-type]
    found: list[Event] = []
    for k in range(34):
        img = np.full((360, 640, 3), 228, np.uint8)
        img[100:140, 60 + 3 * k : 100 + 3 * k] = 40  # motion in the person box, so every frame is scanned
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k / 10, width=640, height=360)
        tracks = [Track(frame=ref, track_id=1, bbox=(20, 60, 560, 200), score=0.9)] if k < 28 else []
        found += det.update(ref, img, tracks)
    assert len(found) == 2


def test_a_reach_split_off_a_lingering_shopper_starts_from_what_the_first_one_left() -> None:
    z, change, actions = ZONES[0].id, ShelfChange("store-x", "cam", ZONES), []
    first = reach_event(z).model_copy(update={"source": MOTION_SOURCE})
    second = first.model_copy(update={"event_id": "e2", "ts": 1.6})
    # a shopper takes a product, the reach is split off while they linger, they put it back and leave
    frames = [(FULL, False, None)] * 8 + [(ONE_GONE, True, None)] * 3 + [(ONE_GONE, True, first)]
    frames += [(FULL, True, None)] * 3 + [(FULL, False, second)] + [(FULL, False, None)] * 8
    for k, (products, busy, closed) in enumerate(frames):
        here = {z} if busy else set()
        out = change.update(_shelf_frame(products), here, [closed] if closed else [], here, ts=k * 0.1)
        actions += [e.data["action"] for e in out]
    assert actions == ["pickup", "put_back"]


def test_a_second_reach_under_a_lingering_shopper_is_judged_on_its_own_change_not_the_pair() -> None:
    z, change, actions = ZONES[0].id, ShelfChange("store-x", "cam", ZONES), []
    first = reach_event(z).model_copy(update={"source": MOTION_SOURCE})
    second = first.model_copy(update={"event_id": "e2", "ts": 1.6})
    swapped = [True, False] + [True] * 4  # a put_back fills slot 0, then a pickup empties slot 1
    frames = [(ONE_GONE, False, None)] * 8 + [(ONE_GONE, True, None)] * 3 + [(FULL, True, first)]
    frames += [(FULL, True, None)] * 3 + [(swapped, True, second)] + [(swapped, False, None)] * 8
    for k, (products, busy, closed) in enumerate(frames):
        out = change.update(
            _shelf_frame(products), {z} if busy else set(), [closed] if closed else [], ts=k * 0.1
        )
        actions += [e.data["action"] for e in out]
    assert actions == ["put_back", "pickup"]


def test_the_tail_of_a_split_reach_with_a_person_in_view_between_them_is_not_a_second_item_change() -> None:
    z, change, actions = ZONES[0].id, ShelfChange("store-x", "cam", ZONES), []
    first = reach_event(z).model_copy(update={"source": MOTION_SOURCE})
    tail = first.model_copy(update={"event_id": "e2", "ts": first.ts + 0.2})
    x0, y0, _, _ = zone_rect(ZONES[0], 640, 360)
    person = _shelf_frame(FULL)  # a body at the zone's side: edges in the context ring, none on the shelf
    person[y0 + 10 : y0 + 90, x0 - 14 : x0 - 2] = (np.arange(12) % 2 * 255).astype(np.uint8)[None, :, None]
    frames = [(_shelf_frame(ONE_GONE), False, None)] * 8 + [(_shelf_frame(ONE_GONE), True, None)] * 3
    frames += [(person, True, first), (person, True, None), (_shelf_frame(FULL), True, tail)]
    frames += [(_shelf_frame(FULL), False, None)] * 8
    for k, (img, busy, closed) in enumerate(frames):
        out = change.update(img, {z} if busy else set(), [closed] if closed else [], ts=k * 0.1)
        actions += [e.data["action"] for e in out]
    assert actions == ["put_back"]


def test_a_pose_reach_closed_under_a_lingering_shopper_still_waits_for_the_zone_to_clear() -> None:
    z, change, actions = ZONES[0].id, ShelfChange("store-x", "cam", ZONES), []
    first = reach_event(z)  # source "t": not the motion detector's
    frames = [(FULL, False, None)] * 8 + [(ONE_GONE, True, first)] + [(ONE_GONE, True, None)] * 3
    frames += [(FULL, True, None)] * 3 + [(FULL, False, None)] * 8
    for k, (products, busy, closed) in enumerate(frames):
        here = {z} if busy else set()
        out = change.update(_shelf_frame(products), here, [closed] if closed else [], here, ts=k * 0.1)
        actions += [e.data["action"] for e in out]
    assert actions == ["touch"]  # judged on the cleared shelf, not on the view while the person stood there


def test_a_stretch_with_no_frames_counts_as_time_the_hand_was_out_of_the_zone() -> None:
    path = [(320 + 15 * k, 70) for k in range(18)]  # the hand walks out of the zone
    det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=MovingHands(path))  # type: ignore[arg-type]
    found: list[Event] = []
    for k, ts in enumerate([k / 10 for k in range(10)] + [2.0]):  # 1.1 s with no frames before the last one
        img = np.full((360, 640, 3), 228, np.uint8)
        img[100:140, 60 + 3 * k : 100 + 3 * k] = 40  # motion in the person box, so every frame is scanned
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=ts, width=640, height=360)
        track = Track(frame=ref, track_id=1, bbox=(20, 60, 560, 200), score=0.9)
        found += det.update(ref, img, [track])
    assert len(found) == 1  # the reach is over, with the shopper still there: the next one starts fresh


@pytest.mark.parametrize("dt", [0.1, 0.2])
def test_a_hand_sweeping_across_the_zone_is_not_a_held_touch_but_a_slow_one_is(dt: float) -> None:
    def trial(step: int) -> int:
        path = [(70 + step * k, 70) for k in range(8)]
        det = MotionInteractionDetector("cam", ZONES, Interaction(), hands=MovingHands(path))  # type: ignore[arg-type]
        found: list[Event] = []
        for k in range(16):
            img = np.full((360, 640, 3), 228, np.uint8)
            img[150:190, 60 + 3 * k : 100 + 3 * k] = 40  # motion below the zone: every frame is scanned
            ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=k * dt, width=640, height=360)
            tracks = (
                [Track(frame=ref, track_id=1, bbox=(20, 60, 560, 200), score=0.9)]
                if 2 <= k < 2 + round(0.4 / dt)
                else []
            )
            found += det.update(ref, img, tracks)
        return len(found)

    assert (trial(WIN + 8), trial(2)) == (0, 1)


def test_a_change_made_inside_another_reachs_window_is_cut_from_this_reachs_views() -> None:
    gap, restocked, taken = [True, True, False, True, True, True], FULL, [True, True, True, True, False, True]
    z, w, h = ZONES[0], 640, 360
    view = lambda products: crop(_shelf_frame(products), z, MARGIN)  # noqa: E731 (a one-line crop of the shelf)
    # slot 2 is restocked at 1.2 s in the first reach (1.0-1.5 s), slot 4 emptied at 2.2 s in the second
    frames = (
        [(0.9, view(gap))] + [(1.2 + 0.1 * k, view(restocked)) for k in range(10)] + [(2.2, view(taken))] * 2
    )
    trail = [(ts, img, None) for ts, img in frames]
    mask, first, second = zone_mask(z, w, h), (1.0, 1.5), (2.0, 2.5)
    both = classify(view(gap), view(taken), mask, MARGIN)
    mine = classify(view(gap), view(taken), mask, MARGIN, trail, first, [second])
    theirs = classify(view(gap), view(taken), mask, MARGIN, trail, second, [first])
    assert (mine[0], theirs[0]) == ("put_back", "pickup")
    assert (
        mine[2] < 0.7 * both[2] and theirs[2] < 0.7 * both[2]
    )  # each keeps about half of what the pair changed
    assert classify(view(gap), view(taken), mask, MARGIN, trail, first, [])[2] == both[2]  # alone: unchanged


def test_a_region_already_changed_under_a_box_in_the_earliest_crop_is_kept_but_one_seen_changing_is_cut() -> (
    None
):
    gap, restocked, taken = [True, True, False, True, True, True], FULL, [True, True, True, True, False, True]
    z, w, h = ZONES[0], 640, 360
    view = lambda products: crop(_shelf_frame(products), z, MARGIN)  # noqa: E731 (a one-line crop of the shelf)
    body = np.ones(view(gap).shape[:2], bool)  # a shopper over the whole zone
    later = [(1.2 + 0.1 * k, view(restocked), None) for k in range(10)] + [(2.2, view(taken), None)]
    mask, first, other = zone_mask(z, w, h), (1.0, 1.5), [(2.0, 2.5)]
    both = classify(view(gap), view(taken), mask, MARGIN)
    unknown = [(0.9, view(taken), body), *later]  # the body was over slot 4, already empty, from the start
    seen = [(0.9, view(gap), body), *later]  # the body was there but slot 4 was still full: it changed at 2.2
    kept = classify(view(gap), view(taken), mask, MARGIN, unknown, first, other)
    assert kept[2] == both[2]
    cut = classify(view(gap), view(taken), mask, MARGIN, seen, first, other)
    assert cut[2] < 0.7 * both[2]


def test_a_region_already_changed_in_a_trail_that_starts_after_the_reach_did_is_kept() -> None:
    gap, restocked, taken = [True, True, False, True, True, True], FULL, [True, True, True, True, False, True]
    z, w, h = ZONES[0], 640, 360
    view = lambda products: crop(_shelf_frame(products), z, MARGIN)  # noqa: E731 (a one-line crop of the shelf)
    rest = [(1.7 + 0.1 * k, view(restocked), None) for k in range(5)] + [(2.2, view(taken), None)]
    mask, first, other = zone_mask(z, w, h), (1.0, 1.2), [(1.6, 1.9)]
    both = classify(view(gap), view(taken), mask, MARGIN)
    late = classify(view(gap), view(taken), mask, MARGIN, [(1.6, view(restocked), None), *rest], first, other)
    assert late[2] == both[2]  # slot 2 was already restocked when the crops began: it may be this reach's own
    early = classify(view(gap), view(taken), mask, MARGIN, [(0.9, view(gap), None), *rest], first, other)
    assert early[2] < 0.7 * both[2]  # the crops cover the whole reach: slot 2 is seen changing in the other's


def test_a_brief_rescued_tail_with_a_share_near_the_threshold_is_not_a_typed_event() -> None:
    z, change = ZONES[0].id, ShelfChange("store-x", "cam", ZONES)
    data = {"t_end": 1.4, "needs_change": True, "rescued_gap_s": 0.3}
    tail = reach_event(z).model_copy(update={"ts": 1.0, "data": data})
    x0, y0, _, _ = zone_rect(ZONES[0], 640, 360)
    marked = _shelf_frame(FULL)
    marked[y0 + 20 : y0 + 38, x0 + 30 : x0 + 50] = 0  # a patch about 1.5% of the zone changes: past TOUCH_MAX
    seen: list[str | None] = []
    frames = [(_shelf_frame(FULL), False, None)] * 8 + [(marked, True, None)] * 3 + [(marked, True, tail)]
    frames += [(marked, False, None)] * 8
    for k, (img, busy, closed) in enumerate(frames):
        out = change.update(img, {z} if busy else set(), [closed] if closed else [], ts=k * 0.1)
        seen += [e.data["action"] for e in out]
    assert seen == [] and change.dropped.get((z, "weak_touch")) == 1


def still_wrist_events(still: int, wrist: tuple[float, float] | None) -> list[Event]:
    """A person at a shelf zone on a motionless scene, the pose wrist (if any) held at one spot, then gone."""
    zone = StoreZone(id="z", type="shelf", polygon=[(0.2, 0.0), (0.8, 0.0), (0.8, 0.4), (0.2, 0.4)])
    det = MotionInteractionDetector("c", [zone], Interaction(still_pose_frames=still))
    img, out = np.full((240, 320, 3), 90, np.uint8), []
    for k in range(24):
        ref = FrameRef(camera_id="c", epoch=0, seq=k, frame_idx=k, ts=k / 10, width=320, height=240)
        here = k < 12
        tracks = [Track(frame=ref, track_id=1, bbox=(100.0, 40.0, 220.0, 230.0), score=0.9)] if here else []
        out += det.update(ref, img, tracks, {1: wrist} if here and wrist else None)
    return out + det.flush()


def test_a_confident_wrist_held_in_the_zone_opens_a_touch_without_motion_only_when_asked() -> None:
    assert still_wrist_events(0, (0.5, 0.2)) == []
    (touch,) = still_wrist_events(4, (0.5, 0.2))
    assert touch.data["touch_only"] is True and not touch.data.get("needs_change")


def test_the_still_wrist_rule_needs_the_wrist_in_the_zone_for_long_enough() -> None:
    assert still_wrist_events(4, (0.5, 0.8)) == [], "a wrist below the zone is not a touch"
    assert still_wrist_events(4, None) == [], "with no wrist the motion proxy has nothing to hold"
    assert still_wrist_events(20, (0.5, 0.2)) == [], "a wrist in the zone for less than N frames is a pass"


def test_flush_drops_an_in_flight_classification_that_ended_with_no_event() -> None:
    from concurrent.futures import Future

    done: Future = Future()
    done.set_result(None)  # a reach the classifier dropped (no event), still in flight at the close
    change = ShelfChange("s", "cam", [])
    change.running.append(done)
    assert change.flush() == []


def test_a_classification_that_raises_at_flush_is_an_error_event_and_the_rest_still_go_out() -> None:
    from concurrent.futures import Future

    ok, failed = Future(), Future()
    reach = Event(
        type=EventType.SHELF_INTERACTION, camera_id="cam", ts=3.0, track_id=5, zone_id="s1", source="t"
    )
    ok.set_result(reach)
    failed.set_exception(RuntimeError("classifier bug"))
    change = ShelfChange("s", "cam", [])
    change.running += [failed, ok]
    change.jobs[failed] = reach
    out = change.flush()
    assert [e.type for e in out] == [EventType.CAMERA_HEALTH, EventType.SHELF_INTERACTION]
    err = out[0]
    assert (err.zone_id, err.track_id, err.ts, err.data["state"]) == ("s1", 5, 3.0, "classification_failed")
    assert err.data["reason"] == "RuntimeError" and not change.running and not change.jobs


def test_a_classification_that_raises_in_line_does_not_stop_update(monkeypatch) -> None:  # noqa: ANN001
    z = ZONES[0]
    change = ShelfChange("store-x", "cam", ZONES)
    monkeypatch.setattr(change, "_finish", lambda *_a: 1 / 0)
    img = np.full((360, 640, 3), 228, np.uint8)
    reach = Event(
        type=EventType.SHELF_INTERACTION, camera_id="cam", ts=1.0, track_id=7, zone_id=z.id, source="t"
    )
    events = []
    for _ in range(6):
        change.update(img, set(), [])
    change.update(img, {z.id}, [])
    for i in range(4):
        events += change.update(img, set(), [reach] if i == 0 else [])
    events += change.flush()
    assert [e.type for e in events] == [EventType.CAMERA_HEALTH]
    assert events[0].zone_id == z.id and events[0].data["reason"] == "ZeroDivisionError"
