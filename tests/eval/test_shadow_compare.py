"""Checks the shadow-log comparer: parsing, one-to-one pairing per zone rule, typed events, the CLI."""

from __future__ import annotations

import json
from pathlib import Path

from eval import shadow_compare as sc


def event(
    stream: str, zone: str, ts: float, t_end: float, kind: str = "reach", action: str | None = None
) -> dict:
    e = {
        "stream": stream,
        "kind": kind,
        "camera": "cam01",
        "zone": zone,
        "track": 3,
        "ts": ts,
        "t_end": t_end,
    }
    return e | ({"action": action} if kind == "typed" else {})


def line(*args, **kwargs) -> str:  # noqa: ANN002, ANN003
    return f"INFO scs.site.live shadow {json.dumps(event(*args, **kwargs))}"


LOG = [
    "INFO scs.site.live unrelated line",
    line("production", "bay1", 1.0, 2.0),
    line("pose_wrist", "bay1", 1.2, 2.1),
    line("production", "bay3", 10.0, 11.0),
    line("pose_wrist", "bay4", 10.2, 11.0),
    line("production", "bay1", 20.0, 21.0),
    line("pose_wrist", "bay6", 20.0, 21.0),
    line("production", "bay3", 30.0, 31.0),
    line("pose_wrist", "bay3", 40.0, 41.0),
]


def streams(log: list[str]) -> dict:
    return sc.parse(log)["reach"]


def test_parse_splits_kinds_and_streams_in_time_order_and_a_line_without_kind_is_a_reach() -> None:
    old = 'shadow {"stream": "production", "camera": "c", "zone": "z", "track": 1, "ts": 1.0, "t_end": 2.0}'
    got = sc.parse([*reversed(LOG), line("production", "bay2", 5.0, 6.0, "typed", "touch"), old])
    assert set(got) == {"reach", "typed"}
    assert [e["ts"] for e in got["reach"]["production"]] == [1.0, 1.0, 10.0, 20.0, 30.0]
    assert [e["action"] for e in got["typed"]["production"]] == ["touch"]


def test_bay_tolerance_reads_the_trailing_number_and_only_within_the_same_name() -> None:
    assert sc.bay("shelf_12") == ("shelf_", 12) and sc.bay("entrance") == ("entrance", None)
    assert sc.near("bay1", "bay1", 0) and not sc.near("bay1", "bay2", 0)
    assert sc.near("bay1", "bay2", 1) and not sc.near("bay1", "bay3", 1) and sc.near("bay1", "bay3", 2)
    assert not sc.near("bay1", "aisle2", 1) and not sc.near("entrance", "exit", 1)
    assert sc.near("entrance", "exit", None)


def test_each_looser_rule_agrees_on_at_least_as_many_and_every_event_is_counted_once() -> None:
    s = streams(LOG)
    got = [sc.pair(s["production"], s["pose_wrist"], 0.3, bays) for bays in (0, 1, None)]
    assert got == [(1, 3, 3), (2, 2, 2), (3, 1, 1)]
    for agreed, only_p, only_s in got:
        assert agreed + only_p == 4 and agreed + only_s == 4


def test_pairing_is_one_to_one_within_slack_and_prefers_the_closest_zone() -> None:
    one = [event("production", "z", 1.0, 2.0)] * 2
    two = [event("pose_wrist", "z", 1.0, 2.0)]
    assert sc.pair(one, two, 0.5) == (1, 1, 0), "one shadow event cannot agree with two production ones"
    prod = [event("production", "bay2", 1.0, 2.0), event("production", "bay3", 1.0, 2.0)]
    shadow = [event("pose_wrist", "bay3", 1.0, 2.0), event("pose_wrist", "bay4", 1.0, 2.0)]
    assert sc.pair(prod, shadow, 0.1, 1) == (1, 1, 1), "bay3 takes bay3 first, so bay2 and bay4 stay apart"
    assert sc.pair(prod, shadow[:1], 0.1, 0) == (1, 1, 0)
    assert sc.pair(prod, shadow, 5.0) == (1, 1, 1), "a wider slack does not change which zones may agree"


def test_typed_events_must_share_the_action_unless_it_is_ignored() -> None:
    prod = [event("production", "bay1", 1.0, 1.0, "typed", "pickup")]
    shadow = [event("pose_wrist", "bay1", 1.0, 1.0, "typed", "touch")]
    assert sc.pair(prod, shadow, 0.5) == (0, 1, 1)
    assert sc.pair(prod, shadow, 0.5, same_action=False) == (1, 0, 0)


def test_report_has_a_table_per_kind_and_per_zone_and_per_action_counts() -> None:
    typed = [
        line("production", "bay1", 1.0, 1.0, "typed", "pickup"),
        line("pose_wrist", "bay2", 1.1, 1.1, "typed", "touch"),
    ]
    text = sc.report(sc.parse(LOG + typed), 0.3)
    assert "== reach | production 4 | pose wrist 4 | slack 0.3s" in text
    assert "same zone | 1 | 3 | 3 | 1/7 (14%)" in text
    assert "adjacent bay (+-1) | 2 | 2 | 2 | 2/6 (33%)" in text
    assert "time only | 3 | 1 | 1 | 3/5 (60%)" in text
    assert "cam01/bay1 | 2 | 1 | 1 | 1 | 0" in text
    assert "== typed | production 1 | pose wrist 1" in text
    assert (
        "time only | 0 | 1 | 1 | 0/2 (0%)" in text
        and "time only, any action | 1 | 0 | 0 | 1/1 (100%)" in text
    )
    assert "pickup | 1 | 0" in text and "touch | 0 | 1" in text


def test_the_command_line_reads_a_log_file(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    path = tmp_path / "shadow.log"
    path.write_text("\n".join(LOG))
    assert sc.main([str(path), "--slack", "0.3", "--bays", "2"]) == 0
    out = capsys.readouterr().out
    assert "adjacent bay (+-2) | 2 | 2 | 2" in out
