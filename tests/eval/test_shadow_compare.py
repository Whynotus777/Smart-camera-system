"""Checks the shadow-log comparer: parsing, one-to-one pairing, per-zone counts and the command line."""

from __future__ import annotations

import json
from pathlib import Path

from eval import shadow_compare as sc


def line(stream: str, zone: str, ts: float, t_end: float, camera: str = "cam01") -> str:
    event = {"stream": stream, "camera": camera, "zone": zone, "track": 3, "ts": ts, "t_end": t_end}
    return f"INFO scs.site.live shadow {json.dumps(event)}"


LOG = [
    "INFO scs.site.live unrelated line",
    line("production", "bay1", 1.0, 2.0),
    line("pose_wrist", "bay1", 1.2, 2.1),
    line("production", "bay1", 10.0, 11.0),
    line("pose_wrist", "bay2", 20.0, 21.0),
    line("production", "bay3", 30.0, 31.0),
    line("pose_wrist", "bay3", 31.4, 32.0),
    line("pose_wrist", "bay3", 60.0, 61.0),
]


def test_parse_keeps_only_shadow_lines_by_stream_in_time_order() -> None:
    got = sc.parse(reversed(LOG))
    assert [e["ts"] for e in got["production"]] == [1.0, 10.0, 30.0]
    assert [e["zone"] for e in got["pose_wrist"]] == ["bay1", "bay2", "bay3", "bay3"]


def test_pairing_is_one_to_one_within_slack_on_the_same_zone() -> None:
    got = sc.parse(LOG)
    assert sc.pair(got["production"], got["pose_wrist"], 0.3) == (1, 2, 3)
    assert sc.pair(got["production"], got["pose_wrist"], 0.5 + 1.0) == (2, 1, 2), (
        "a wider slack agrees on bay3"
    )
    one = [json.loads(line("production", "z", 1.0, 2.0).split("shadow ")[1])] * 2
    two = [json.loads(line("pose_wrist", "z", 1.0, 2.0).split("shadow ")[1])]
    assert sc.pair(one, two, 0.5) == (1, 1, 0), "one shadow event cannot agree with two production ones"


def test_report_gives_agreement_and_per_zone_counts() -> None:
    text = sc.report(sc.parse(LOG))
    assert "production 3 | pose wrist 4" in text and "agreement 2/5 (40%)" in text
    assert "only in production 1 | only in pose wrist 2" in text
    assert "cam01/bay1 | 2 | 1 | 1 | 1 | 0" in text and "cam01/bay2 | 0 | 1 | 0 | 0 | 1" in text


def test_the_command_line_reads_a_log_file(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    path = tmp_path / "shadow.log"
    path.write_text("\n".join(LOG))
    assert sc.main([str(path), "--slack", "0.3"]) == 0
    assert "agreement 1/6 (17%)" in capsys.readouterr().out
