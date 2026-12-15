"""Reads a LiveService shadow log and prints how far the pose-wrist stream agrees with production's, for reach
and typed events, per zone rule: same zone, adjacent bay, or time only (python -m eval.shadow_compare LOG)."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

Event = dict[str, Any]  # {"stream", "kind", "camera", "zone", "track", "ts", "t_end"[, "action"]} as logged
Streams = dict[str, list[Event]]


def parse(lines: Iterable[str]) -> dict[str, Streams]:
    """The shadow events of a log by kind (reach, typed) and stream, in time order; other lines are ignored.
    A line with no kind is a reach."""
    out: dict[str, Streams] = {}
    for line in lines:
        head, sep, tail = line.partition("shadow {")
        if sep and (event := json.loads("{" + tail)).get("stream") in ("production", "pose_wrist"):
            kind = event.get("kind", "reach")
            out.setdefault(kind, {"production": [], "pose_wrist": []})[event["stream"]].append(event)
    return {k: {s: sorted(es, key=lambda e: e["ts"]) for s, es in v.items()} for k, v in out.items()}


def bay(zone: str) -> tuple[str, int | None]:
    """A zone id split into its name and trailing bay number: shelf_3 is ('shelf_', 3)."""
    m = re.fullmatch(r"(.*?)(\d+)", zone)
    return (m[1], int(m[2])) if m else (zone, None)


def near(a: str, b: str, bays: int | None) -> bool:
    """Same zone, or (bays > 0) the same name within that many bay numbers, or (None) any zone."""
    if bays is None or a == b:
        return True
    (name_a, n_a), (name_b, n_b) = bay(a), bay(b)
    return n_a is not None and n_b is not None and name_a == name_b and abs(n_a - n_b) <= bays


def pair(
    production: Sequence[Event],
    shadow: Sequence[Event],
    slack: float,
    bays: int | None = 0,
    same_action: bool = True,
) -> tuple[int, int, int]:
    """(agreed, only production, only shadow): one-to-one, on the same camera, overlapping within slack
    seconds, and (same_action) with the same action. bays=0 wants the same zone, bays=n a zone within n
    bays, None any zone; closer zones are matched first, so a looser rule never agrees on fewer."""
    free = list(shadow)
    todo = list(production)
    for reach in [0, *range(1, bays + 1)] if bays else [0] if bays == 0 else [0, 1, None]:
        for p in list(todo):
            hit = next(
                (
                    s
                    for s in free
                    if s["camera"] == p["camera"]
                    and near(p["zone"], s["zone"], reach)
                    and (not same_action or s.get("action") == p.get("action"))
                    and s["ts"] <= p["t_end"] + slack
                    and s["t_end"] >= p["ts"] - slack
                ),
                None,
            )
            if hit is not None:
                free.remove(hit)
                todo.remove(p)
    return len(production) - len(todo), len(todo), len(free)


def table(rows: list[tuple[str, tuple[int, int, int]]]) -> list[str]:
    """One line per rule: what agreed, what only one stream had, and agreement over everything seen."""
    out = ["rule | agreed | only production | only pose wrist | agreement"]
    for name, (agreed, only_p, only_s) in rows:
        union = agreed + only_p + only_s
        pct = 100 * agreed / max(1, union)
        out.append(f"{name} | {agreed} | {only_p} | {only_s} | {agreed}/{union} ({pct:.0f}%)")
    return out


def section(kind: str, streams: Streams, slack: float, bays: int) -> list[str]:
    """One kind's counts, its agreement under each zone rule and its per-zone (and per-action) counts."""
    prod, shadow = streams["production"], streams["pose_wrist"]
    rules = [("same zone", 0), (f"adjacent bay (+-{bays})", bays), ("time only", None)]
    rows = [(name, pair(prod, shadow, slack, tol)) for name, tol in rules]
    if kind == "typed":
        rows.append(("time only, any action", pair(prod, shadow, slack, None, same_action=False)))
    out = [f"== {kind} | production {len(prod)} | pose wrist {len(shadow)} | slack {slack}s", *table(rows)]
    out.append("zone | production | pose wrist | agreed | only production | only pose wrist")
    for cam, zone in sorted({(e["camera"], e["zone"]) for e in prod + shadow}):
        p = [e for e in prod if (e["camera"], e["zone"]) == (cam, zone)]
        s = [e for e in shadow if (e["camera"], e["zone"]) == (cam, zone)]
        out.append(f"{cam}/{zone} | {len(p)} | {len(s)} | " + " | ".join(map(str, pair(p, s, slack))))
    if kind == "typed":
        counts = {st: Counter(str(e.get("action")) for e in es) for st, es in streams.items()}
        out.append("action | production | pose wrist")
        out += [
            f"{a} | {counts['production'][a]} | {counts['pose_wrist'][a]}"
            for a in sorted(counts["production"] | counts["pose_wrist"])
        ]
    return out


def report(kinds: dict[str, Streams], slack: float = 0.5, bays: int = 1) -> str:
    """Every kind's section, as text."""
    return "\n".join(line for k in sorted(kinds) for line in section(k, kinds[k], slack, bays))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--slack", type=float, default=0.5, help="s two events may be apart and still agree")
    ap.add_argument("--bays", type=int, default=1, help="how many bays apart still counts as adjacent")
    args = ap.parse_args(argv)
    print(report(parse(args.log.read_text().splitlines()), args.slack, args.bays))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
