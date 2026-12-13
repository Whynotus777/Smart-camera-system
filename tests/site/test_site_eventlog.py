"""Event log: idempotent inserts, clip-job lifecycle, hourly counts and pruning."""

from __future__ import annotations

from pathlib import Path

from scs.contracts import Event, EventType
from scs.site.eventlog import EventLog


def ev(i: int, ts: float) -> Event:
    return Event(event_id=f"e{i}", type=EventType.SHELF_INTERACTION, camera_id="cam01", ts=ts, zone_id="s1",
                 track_id=i, source="test")


def test_insert_is_idempotent_and_jobs_follow_events(tmp_path: Path):
    log = EventLog(tmp_path / "db" / "e.sqlite")
    assert log.add([ev(1, 100.0), ev(2, 200.0)], {"e1": (96.0, 104.0)}) == 2
    assert log.add([ev(1, 100.0)], {"e1": (96.0, 104.0)}) == 0
    assert log.event("e2").track_id == 2
    assert log.due_clips(103.0) == [] and [j.event_id for j in log.due_clips(104.0)] == ["e1"]


def test_clip_lifecycle(tmp_path: Path):
    log = EventLog(tmp_path / "e.sqlite")
    log.add([ev(1, 100.0), ev(2, 101.0)], {"e1": (96.0, 104.0), "e2": (97.0, 105.0)})
    log.clip_attempt("e1")
    log.clip_done("e1", tmp_path / "c.mp4")
    log.clip_attempt("e2")
    log.clip_failed("e2", "boom", final=False)
    assert [j.attempts for j in log.due_clips(1e9)] == [1]
    log.clip_failed("e2", "boom", final=True)
    assert log.clip_counts() == {"done": 1, "failed": 1} and log.due_clips(1e9) == []


def test_counts_and_prune(tmp_path: Path):
    log = EventLog(tmp_path / "e.sqlite")
    log.add([ev(1, 3600.0), ev(2, 3700.0), ev(3, 7300.0)], {"e1": (0.0, 1.0)})
    assert log.per_hour(0) == [{"hour": 3600, "type": "shelf_interaction", "count": 2},
                               {"hour": 7200, "type": "shelf_interaction", "count": 1}]
    assert log.per_camera(3650) == {"cam01": {"shelf_interaction": 2}}
    assert log.prune(3650) == 1 and log.clip_counts() == {}


def test_people_rows_are_per_camera_windowed_and_pruned(tmp_path: Path):
    log = EventLog(tmp_path / "e.sqlite")
    log.add_people("cam01", 10.0, 640, 360, [(1.0, 2.0, 3.0, 4.0)])
    log.add_people("cam01", 11.0, 640, 360, [])  # an analysed frame with nobody in it is a row too
    log.add_people("cam02", 10.0, 640, 360, [(5.0, 6.0, 7.0, 8.0)])
    assert log.people_between("cam01", 9.0, 10.5) == [(10.0, 640, 360, [[1.0, 2.0, 3.0, 4.0]])]
    assert len(log.people_between("cam01", 0.0, 99.0)) == 2
    for i in range(500):
        log.add_people("cam01", 1e6 + i, 640, 360, [])
    assert log.people_between("cam01", 0.0, 99.0) == []  # older than PEOPLE_KEEP_S
