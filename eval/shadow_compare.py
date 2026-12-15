"""Reads a LiveService shadow log and prints how far the pose-wrist stream agrees with production's:
agreement, events only in one stream and per-zone counts (python -m eval.shadow_compare LOG)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

Event = dict[str, Any]  # {"stream", "camera", "zone", "track", "ts", "t_end"} as logged


def parse(lines: Iterable[str]) -> dict[str, list[Event]]:
    """The shadow events of a log by stream, in time order; any other line is ignored."""
    out: dict[str, list[Event]] = {"production": [], "pose_wrist": []}
    for line in lines:
        head, sep, tail = line.partition("shadow {")
        if sep and (event := json.loads("{" + tail)).get("stream") in out:
            out[event["stream"]].append(event)
    return {s: sorted(es, key=lambda e: e["ts"]) for s, es in out.items()}


def pair(production: Sequence[Event], shadow: Sequence[Event], slack: float) -> tuple[int, int, int]:
    """(agreed, only production, only shadow): each production event takes the first free shadow event on
    its camera and zone that overlaps it within slack seconds."""
    free = list(shadow)
    agreed = 0
    for p in production:
        hit = next(
            (
                s
                for s in free
                if (s["camera"], s["zone"]) == (p["camera"], p["zone"])
                and s["ts"] <= p["t_end"] + slack
                and s["t_end"] >= p["ts"] - slack
            ),
            None,
        )
        if hit is not None:
            free.remove(hit)
            agreed += 1
    return agreed, len(production) - agreed, len(free)


def report(streams: dict[str, list[Event]], slack: float = 0.5) -> str:
    """Agreement overall and per camera zone, as text."""
    prod, shadow = streams["production"], streams["pose_wrist"]
    zones = sorted({(e["camera"], e["zone"]) for e in prod + shadow})
    rows = []
    for cam, zone in zones:
        p = [e for e in prod if (e["camera"], e["zone"]) == (cam, zone)]
        s = [e for e in shadow if (e["camera"], e["zone"]) == (cam, zone)]
        rows.append((f"{cam}/{zone}", len(p), len(s), *pair(p, s, slack)))
    agreed, only_p, only_s = pair(prod, shadow, slack)
    union = agreed + only_p + only_s
    head = [
        f"production {len(prod)} | pose wrist {len(shadow)} | slack {slack}s",
        f"agreement {agreed}/{union} ({100 * agreed / max(1, union):.0f}%)",
        f"only in production {only_p} | only in pose wrist {only_s}",
        "zone | production | pose wrist | agreed | only production | only pose wrist",
    ]
    return "\n".join(head + [f"{z} | {p} | {s} | {a} | {op} | {os}" for z, p, s, a, op, os in rows])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--slack", type=float, default=0.5, help="s two events may be apart and still agree")
    args = ap.parse_args(argv)
    print(report(parse(args.log.read_text().splitlines()), args.slack))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
