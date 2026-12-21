"""Checks the split-or-second-touch analysis: arm states from keypoints, verdicts, pairing and the table."""

from __future__ import annotations

import json
from pathlib import Path

from eval import shadow_splits as ss
from eval.shelf_reach import Config

CFG = Config(Path("."), Path("."), ["v"], Path("."), x=(0.0, 1.0), y=(0.3, 0.5))


def body(wrist_y: float, sure: float = 1.0, elbow_y: float | None = None) -> list[list[float]]:
    """COCO 5..16 in a 100 x 100 frame: a left arm from a shoulder at y=10 through the elbow to the wrist."""
    kps = [[50.0, 10.0, 1.0]] * 12
    kps[0] = [50.0, 10.0, sure]  # left shoulder
    kps[2] = [50.0, 10 + (wrist_y - 10) / 2 if elbow_y is None else elbow_y, sure]  # left elbow
    kps[4] = [50.0, wrist_y, sure]  # left wrist
    kps[1], kps[3], kps[5] = ([50.0, 10.0, 0.0],) * 3  # the right arm is not seen
    return kps


def row(k: int, wrist_y: float | None, sure: float = 1.0, elbow_y: float | None = None) -> dict:
    kps = {} if wrist_y is None else {"1": body(wrist_y, sure, elbow_y)}
    return {"k": k, "w": 100, "h": 100, "boxes": [], "ids": [], "kps": kps}


def test_the_arm_is_inside_outside_withdrawn_or_unsure() -> None:
    state = lambda r: ss.arm_state(r, "1", CFG, 0.3)  # noqa: E731
    assert state(row(0, 40)) == "inside" and state(row(0, 20)) == "outside"
    assert state(row(0, 12, elbow_y=30)) == "withdrawn", "a seen arm held in against the body"
    assert state(row(0, 40, sure=0.1)) == "unsure" and state(row(0, None)) == "unsure"


def test_one_frame_off_the_shelf_or_withdrawn_makes_a_second_touch() -> None:
    assert ss.verdict(["inside", "inside"]) == "split"
    assert ss.verdict(["inside", "withdrawn", "inside"]) == "second touch"
    assert ss.verdict(["inside", "outside"]) == "second touch"
    assert ss.verdict(["unsure", "inside"]) == "unknown" and ss.verdict([]) == "unknown"


def event(zone: str, ts: float, t_end: float, stream: str = "pose_wrist") -> dict:
    return {
        "stream": stream,
        "kind": "typed",
        "camera": "c",
        "zone": zone,
        "track": 1,
        "ts": ts,
        "t_end": t_end,
        "action": "touch",
    }


def test_pairs_are_consecutive_events_of_one_zone_within_the_gap() -> None:
    es = [event("bay1", 1, 2), event("bay1", 3, 4), event("bay2", 2.5, 3), event("bay1", 9, 10)]
    got = ss.pairs(es, 1.0)
    assert [(a["ts"], b["ts"]) for a, b in got] == [(1, 3)]
    assert ss.pairs(es, 0.5) == [] and len(ss.pairs(es, 5.0)) == 2


def test_analyse_counts_a_held_wrist_as_a_split_and_a_withdrawn_one_as_a_second_touch() -> None:
    rows = [
        row(k, 40) if k != 4 else row(k, 12, elbow_y=30) for k in range(10)
    ]  # 5 fps: the arm is withdrawn only at 0.8 s
    log = [
        "shadow " + json.dumps(e)
        for e in (
            event("bay1", 0.0, 0.2),
            event("bay1", 0.4, 0.6),
            event("bay1", 1.0, 1.2),
            event("bay1", 1.0, 1.2, "production"),
        )
    ]
    text = "\n".join(ss.analyse(rows, log, CFG, fps=5.0))
    assert "0.25 | 1 | 1 | 0 | 0" in text and "0.5 | 2 | 1 | 1 | 0" in text, text
    assert "2.0 | 2 | 1 | 1 | 0" in text, text
    assert "pose-only typed events: 2" in text and "split, 0.20 s after the previous one" in text
    assert "0.0-0.2 touch: not a later half" in text
