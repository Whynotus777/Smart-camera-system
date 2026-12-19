"""Tests for shelf_eval_wrist: unclassified never_cleared events are counted apart and never scored."""

from scs.contracts import Event, EventType
from scs.site.shelf_eval import Truth
from scs.site.shelf_eval_wrist import sort_events


def reach(ts: float, action: str | None, why: str | None = None) -> Event:
    data = {"action": action, "t_end": ts + 1.0, **({"unclassified": why} if why else {})}
    return Event(
        event_id=f"e{ts}",
        type=EventType.SHELF_INTERACTION,
        camera_id="c",
        ts=ts,
        track_id=1,
        zone_id="z",
        confidence=0.9,
        source="t",
        data=data,
    )


def test_unclassified_never_cleared_events_are_counted_not_scored() -> None:
    truth = [Truth(zone="z", type="touch", t_start=0.0, t_end=1.0)]
    tally, causes = sort_events(
        [reach(0.0, "touch"), reach(5.0, None, "never_cleared"), reach(9.0, None)], truth
    )
    assert dict(tally) == {"tp": 1, "unclassified": 1, "truth": 1, "miss": 0}
    assert not causes


def test_a_run_without_the_flag_has_no_unclassified_count() -> None:
    tally, _ = sort_events([reach(9.0, None)], [])
    assert "unclassified" not in tally or tally["unclassified"] == 0
