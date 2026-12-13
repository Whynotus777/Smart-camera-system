"""Shelf reaches end to end: before/after classification, the versioned shelf event, zone validation, the
/metrics counters, and the synthetic eval's precision and recall gates for both reach paths."""

from __future__ import annotations

import numpy as np
import pytest

from scs.contracts import Event, EventType
from scs.site.config import StoreConfig, StoreZone, check
from scs.site.metrics import render
from scs.site.shelf import SHELF_SCHEMA, ShelfChange, classify
from scs.site.shelf_eval import ZONES, evaluate, sprite

# Measured on seed 7 (60 reaches, 640x360): pose path 1.00 everywhere; the box + motion path over-calls touch
# (the arm's motion in the other zone the box also overlaps), so its touch gate is lower.
GATES = {
    "pose": {"pickup": (0.9, 0.9), "put_back": (0.9, 0.9), "touch": (0.9, 0.9)},
    "motion": {"pickup": (0.9, 0.9), "put_back": (0.9, 0.9), "touch": (0.5, 0.7)},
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


@pytest.fixture(scope="module")
def report() -> dict:
    return evaluate(seed=7, n=60)


@pytest.mark.parametrize("path", ["pose", "motion"])
def test_synthetic_eval_meets_its_precision_and_recall_gates(report: dict, path: str) -> None:
    for action, (p_min, r_min) in GATES[path].items():
        got = report[path]["by_type"][action]
        print(
            f"SHELF {path} {action} precision={got['precision']} recall={got['recall']} "
            f"({got['n_pred']} predicted, {got['n_truth']} true) {report[path]['ms_per_frame']} ms/frame"
        )
        assert got["precision"] >= p_min and got["recall"] >= r_min, (path, action, got)
    assert report[path]["ms_per_frame"] < 20
