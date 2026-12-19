"""Checks the real-store shadow run check: its verdicts on a healthy, a sparse and a broken shadow run."""

from __future__ import annotations

import json
from pathlib import Path

from eval import shadow_check as ck
from eval import shadow_compare as sc


def line(stream: str, zone: str, ts: float, action: str | None = "touch") -> str:
    e = {"stream": stream, "kind": "typed", "camera": "c", "zone": zone, "track": 1, "ts": ts, "t_end": ts}
    return "shadow " + json.dumps(e | {"action": action})


def run(n: int, pose_every: int = 1, cut: int = 0) -> list[str]:
    """n production touches 10 s apart; the pose path reports every pose_every-th; cut truncated ones."""
    out = [line("production", f"bay{i % 4}", 10.0 * i) for i in range(n)]
    out += [line("pose_wrist", f"bay{i % 4}", 10.0 * i) for i in range(0, n, pose_every)]
    return out + [line("production", "bay1", 1000.0 + i, None) for i in range(cut)]


LIMITS = ck.Limits()


def verdict(log: list[str], limits: ck.Limits = LIMITS) -> str:
    return ck.check(sc.parse(log), 0.5, 1, limits)[1]


def test_a_run_where_the_pose_path_reports_what_production_does_passes() -> None:
    assert verdict(run(30)) == "PASS"


def test_too_few_production_events_is_inconclusive_not_a_pass() -> None:
    assert verdict(run(5)).startswith("INCONCLUSIVE: 5 production typed events")


def test_a_pose_path_that_misses_most_events_or_floods_fails() -> None:
    assert verdict(run(30, pose_every=3)) == "FAIL"
    flood = run(30) + [line("pose_wrist", f"bay{i % 4}", 5.0 + 10.0 * i) for i in range(30)]
    assert verdict(flood) == "FAIL", "twice as many pose events as production"


def test_truncated_events_are_counted_apart_and_too_many_fail() -> None:
    assert verdict(run(30, cut=2)) == "PASS"
    assert verdict(run(30, cut=20)) == "FAIL"


def test_the_command_line_reads_several_logs_as_one_run(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    parts = (
        run(12),
        [line(s, "bay2", 500.0 + 10 * i) for i in range(12) for s in ("production", "pose_wrist")],
    )
    paths = [tmp_path / "a.log", tmp_path / "b.log"]
    for path, part in zip(paths, parts, strict=True):
        path.write_text("\n".join(part))
    assert ck.main([str(p) for p in paths]) == 0
    out = capsys.readouterr().out
    assert "== shadow run check" in out and out.rstrip().endswith("PASS")
    assert ck.main([str(paths[0])]) == 0 and "INCONCLUSIVE" in capsys.readouterr().out
