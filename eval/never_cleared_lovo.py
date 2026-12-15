"""Leave-one-video-out check of a low-peak-motion-and-long-event suppressor on labelled never_cleared events."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

Row = dict  # video, label ("yes" or "no"), peak (zone motion), dur (event seconds)


def fit(train: Sequence[Row], allowed_yes_lost: int) -> tuple[int, float, float]:
    """(no removed, peak cut, dur cut): most no events removed, at most allowed_yes_lost yes ones lost."""
    best = (0, 0.0, float("inf"))  # the empty rule: nothing is below a peak of 0
    for t1 in sorted({r["peak"] for r in train}) + [1e9]:
        for t2 in sorted({r["dur"] for r in train}):
            cut = [r for r in train if r["peak"] < t1 and r["dur"] > t2]
            if sum(r["label"] == "yes" for r in cut) <= allowed_yes_lost:
                got = sum(r["label"] == "no" for r in cut)
                if got > best[0]:
                    best = (got, t1, t2)
    return best


def leave_one_video_out(rows: Sequence[Row], allowed_yes_lost: int) -> dict[str, int]:
    """No events removed and yes events lost over held-out videos, each cut fitted without its own video."""
    removed = lost = 0
    for video in sorted({r["video"] for r in rows}):
        _, t1, t2 = fit([r for r in rows if r["video"] != video], allowed_yes_lost)
        for r in rows:
            if r["video"] == video and r["peak"] < t1 and r["dur"] > t2:
                removed += r["label"] == "no"
                lost += r["label"] == "yes"
    return {
        "no_removed": removed,
        "no_total": sum(r["label"] == "no" for r in rows),
        "yes_lost": lost,
        "yes_total": sum(r["label"] == "yes" for r in rows),
    }


if __name__ == "__main__":
    data = [r for r in json.loads(Path(sys.argv[1]).read_text()) if r["label"] in ("yes", "no")]
    for allowed in (0, 1):
        print(f"<= {allowed} yes lost in training:", leave_one_video_out(data, allowed))
