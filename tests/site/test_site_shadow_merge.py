"""Checks the shadow merge: a wrist held in the shelf front joins split events, a retract does not."""

from __future__ import annotations

from scs.contracts import Event, EventType
from scs.site.config import StoreZone
from scs.site.shadow_merge import HOLD_LIMIT_S, HeldMerge

ZONES = [StoreZone(id="bay1", type="shelf", polygon=[(0.0, 0.3), (1.0, 0.3), (1.0, 0.5), (0.0, 0.5)])]
INSIDE, OUTSIDE = (0.5, 0.4), (0.5, 0.1)


def typed(ts: float, t_end: float, action: str | None = "touch", zone: str = "bay1", track: int = 1) -> Event:
    return Event(
        type=EventType.SHELF_INTERACTION,
        camera_id="c",
        ts=ts,
        track_id=track,
        zone_id=zone,
        source="t",
        data={"t_end": t_end, "action": action},
    )


def run(
    wrist_at: dict[float, tuple[float, float] | None], events: list[Event], held_s: float = 1.0
) -> list[Event]:
    """Frames every 0.2 s up to 3 s with the track's wrist where wrist_at says (inside by default); each
    event is pushed on the first frame after it ends."""
    merge, out = HeldMerge(held_s, ZONES), []
    for k in range(16):
        ts = round(k * 0.2, 1)
        merge.see(ts, {1: wrist_at.get(ts, INSIDE)})
        out += merge.push(ts, [e for e in events if e.data["t_end"] - 0.05 <= ts < e.data["t_end"] + 0.15])
    return out + merge.flush()


def spans(events: list[Event]) -> list[tuple[float, float]]:
    return sorted((e.ts, e.data["t_end"]) for e in events)


def test_a_wrist_held_inside_through_the_gap_joins_the_two_events() -> None:
    got = run({}, [typed(0.0, 0.4), typed(1.0, 1.4)])
    assert spans(got) == [(0.0, 1.4)] and got[0].data["action"] == "touch"


def test_a_real_retract_and_return_stays_two_events() -> None:
    assert spans(run({0.6: OUTSIDE}, [typed(0.0, 0.4), typed(1.0, 1.4)])) == [(0.0, 0.4), (1.0, 1.4)]
    assert len(run({0.8: None}, [typed(0.0, 0.4), typed(1.0, 1.4)])) == 2, "an unsure wrist is not held"


def test_events_further_apart_than_the_gap_or_of_another_action_zone_or_track_stay_apart() -> None:
    assert len(run({}, [typed(0.0, 0.4), typed(1.8, 2.2)])) == 2
    assert len(run({}, [typed(0.0, 0.4), typed(1.0, 1.4, "pickup")])) == 2
    assert len(run({}, [typed(0.0, 0.4), typed(1.0, 1.4, zone="bay2")])) == 2
    assert len(run({}, [typed(0.0, 0.4), typed(1.0, 1.4, track=2)])) == 2
    assert len(run({}, [typed(0.0, 0.4, None), typed(1.0, 1.4, None)])) == 2, "truncated events never join"


def test_a_chain_of_splits_becomes_one_event_and_an_old_held_event_is_let_go() -> None:
    assert spans(run({}, [typed(0.0, 0.4), typed(1.0, 1.4), typed(2.0, 2.4)])) == [(0.0, 2.4)]
    merge = HeldMerge(1.0, ZONES)
    assert merge.push(0.0, [typed(0.0, 0.4)]) == [] and len(merge.held) == 1
    assert len(merge.push(0.4 + HOLD_LIMIT_S + 1, [])) == 1 and not merge.held


def test_a_wrist_outside_every_zone_or_missing_is_never_inside() -> None:
    merge = HeldMerge(1.0, ZONES)
    merge.see(0.0, None)
    merge.see(0.2, {1: OUTSIDE})
    assert [on for _, on in merge.frames] == [frozenset(), frozenset()]
