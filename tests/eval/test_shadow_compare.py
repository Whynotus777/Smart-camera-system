"""Checks the shadow-log comparer: parsing, one-to-one pairing per zone rule, typed events, the CLI."""

from __future__ import annotations

import json
import random
from itertools import permutations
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


def test_zone_gap_reads_the_trailing_number_and_only_within_the_same_name() -> None:
    assert sc.bay("shelf_12") == ("shelf_", 12) and sc.bay("entrance") == ("entrance", None)
    assert sc.zone_gap("bay1", "bay1") == 0 and sc.zone_gap("bay1", "bay3") == 2
    assert sc.zone_gap("bay1", "aisle2") == 99 and sc.zone_gap("entrance", "exit") == 99


def test_assign_finds_the_least_total_cost_even_when_the_cheapest_cell_is_a_trap() -> None:
    assert sc.assign([[1, 2], [1, 9]]) == [1, 0], "row 0 gives up its cheapest cell so row 1 can have its own"
    assert sc.assign([[4, 1, 2], [2, 0, 5]]) == [2, 1]
    assert sc.assign([[7]]) == [0]


def test_assign_matches_brute_force_on_random_matrices() -> None:
    rng = random.Random(7)  # noqa: S311
    for _ in range(40):
        n = rng.randint(1, 4)
        m = n + rng.randint(0, 2)
        grid = [[rng.randint(0, 9) for _ in range(m)] for _ in range(n)]
        best = min(
            sum(grid[i][c] for i, c in enumerate(cols)) for cols in permutations(range(len(grid[0])), n)
        )
        assert sum(grid[i][c] for i, c in enumerate(sc.assign(grid))) == best


def test_each_looser_rule_agrees_on_at_least_as_many_and_every_event_is_counted_once() -> None:
    s = streams(LOG)
    got = [sc.pair(s["production"], s["pose_wrist"], 0.3, bays) for bays in (0, 1, None)]
    assert got == [(1, 3, 3), (2, 2, 2), (3, 1, 1)]
    for agreed, only_p, only_s in got:
        assert agreed + only_p == 4 and agreed + only_s == 4


def test_pairing_is_one_to_one_within_slack_and_optimal_where_greedy_closest_first_is_not() -> None:
    one = [event("production", "z", 1.0, 2.0)] * 2
    two = [event("pose_wrist", "z", 1.0, 2.0)]
    assert sc.pair(one, two, 0.5) == (1, 1, 0), "one shadow event cannot agree with two production ones"
    prod = [event("production", "bay2", 1.0, 2.0), event("production", "bay3", 1.0, 2.0)]
    shadow = [event("pose_wrist", "bay3", 1.0, 2.0), event("pose_wrist", "bay4", 1.0, 2.0)]
    assert sc.pair(prod, shadow, 0.1, 1) == (2, 0, 0), "bay2-bay3 and bay3-bay4 beats taking bay3-bay3 first"
    agreed, _, _ = sc.match(prod, shadow, 0.1, 1)
    assert [(p["zone"], s["zone"]) for p, s in agreed] == [("bay2", "bay3"), ("bay3", "bay4")]
    assert sc.pair(prod, shadow[:1], 0.1, 0) == (1, 1, 0)
    assert sc.pair(prod, shadow, 5.0) == (1, 1, 1), "a wider slack does not change which zones may agree"


def test_among_equal_counts_the_closer_zone_and_time_win() -> None:
    prod = [event("production", "bay2", 1.0, 1.0)]
    shadow = [event("pose_wrist", "bay3", 1.0, 1.0), event("pose_wrist", "bay2", 1.2, 1.2)]
    agreed, _, only_s = sc.match(prod, shadow, 0.5, 1)
    assert agreed[0][1]["zone"] == "bay2" and only_s[0]["zone"] == "bay3"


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


def test_typed_events_flushed_before_a_classification_are_truncated_not_scored() -> None:
    log = [
        line("production", "bay1", 1.0, 1.0, "typed", "touch"),
        line("pose_wrist", "bay1", 1.0, 1.0, "typed", "touch"),
        line("production", "bay3", 72.8, 74.8, "typed", None),
    ]
    got = sc.parse(log)
    assert len(got["truncated"]["production"]) == 1 and len(got["typed"]["production"]) == 1
    text = sc.report(got)
    assert "== typed | production 1 | pose wrist 1" in text and "same zone | 1 | 0 | 0 | 1/1 (100%)" in text
    assert "== truncated before classified, not scored | production 1 | pose wrist 0" in text
