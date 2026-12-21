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
_NO_PAIR = 1e9  # cost of a pair that may not agree, far above any real total


def parse(lines: Iterable[str]) -> dict[str, Streams]:
    """The shadow events of a log by kind (reach, typed) and stream, in time order; other lines are ignored.
    A line with no kind is a reach; a typed event with no action was flushed before it was classified, so
    it is kept apart as truncated and never scored."""
    out: dict[str, Streams] = {}
    for line in lines:
        head, sep, tail = line.partition("shadow {")
        if sep and (event := json.loads("{" + tail)).get("stream") in ("production", "pose_wrist"):
            kind = event.get("kind", "reach")
            if kind == "typed" and event.get("action") is None:
                kind = "truncated"
            out.setdefault(kind, {"production": [], "pose_wrist": []})[event["stream"]].append(event)
    return {k: {s: sorted(es, key=lambda e: e["ts"]) for s, es in v.items()} for k, v in out.items()}


def bay(zone: str) -> tuple[str, int | None]:
    """A zone id split into its name and trailing bay number: shelf_3 is ('shelf_', 3)."""
    m = re.fullmatch(r"(.*?)(\d+)", zone)
    return (m[1], int(m[2])) if m else (zone, None)


def zone_gap(a: str, b: str) -> int:
    """0 for the same zone, the bay numbers' difference within one name, otherwise 99."""
    (name_a, n_a), (name_b, n_b) = bay(a), bay(b)
    if a == b:
        return 0
    return abs(n_a - n_b) if n_a is not None and n_b is not None and name_a == name_b else 99


def assign(cost: list[list[float]]) -> list[int]:
    """Hungarian method: the column each row takes, at least total cost; needs no more rows than columns."""
    n, m = len(cost), len(cost[0])
    u, v, way, col = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)  # col: row in column j
    for i in range(1, n + 1):
        col[0], j0 = i, 0
        low, used = [float("inf")] * (m + 1), [False] * (m + 1)
        while col[j0]:
            used[j0], i0, delta, j1 = True, col[j0], float("inf"), 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < low[j]:
                        low[j], way[j] = cur, j0
                    if low[j] < delta:
                        delta, j1 = low[j], j
            for j in range(m + 1):
                if used[j]:
                    u[col[j]] += delta
                    v[j] -= delta
                else:
                    low[j] -= delta
            j0 = j1
        while j0:
            col[j0] = col[way[j0]]
            j0 = way[j0]
    out = [0] * n
    for j in range(1, m + 1):
        if col[j]:
            out[col[j] - 1] = j - 1
    return out


def match(
    production: Sequence[Event],
    shadow: Sequence[Event],
    slack: float,
    bays: int | None = 0,
    same_action: bool = True,
) -> tuple[list[tuple[Event, Event]], list[Event], list[Event]]:
    """(agreed pairs, only production, only shadow). Events pair one-to-one on the same camera when they
    overlap within slack seconds, lie within bays bays (None: any zone) and (same_action) share their action.
    The pairing agrees on as many as possible, then at the least zone distance and time apart."""
    reach = float("inf") if bays is None else bays
    edges: dict[tuple[int, int], float] = {}
    for i, p in enumerate(production):
        for j, s in enumerate(shadow):
            apart = zone_gap(p["zone"], s["zone"])
            if (
                s["camera"] == p["camera"]
                and apart <= reach
                and (not same_action or s.get("action") == p.get("action"))
                and s["ts"] <= p["t_end"] + slack
                and s["t_end"] >= p["ts"] - slack
            ):
                edges[i, j] = 10 * apart + abs(s["ts"] - p["ts"])
    parent = list(range(len(production) + len(shadow)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        parent[find(i)] = find(len(production) + j)
    groups: dict[int, tuple[set[int], set[int]]] = {}
    for i, j in edges:
        ps, ss = groups.setdefault(find(i), (set(), set()))
        ps.add(i)
        ss.add(j)
    pairs: list[tuple[int, int]] = []
    for ps, ss in groups.values():  # events that can pair at all form small independent groups
        rows, cols = sorted(ps), sorted(ss)
        flip = len(rows) > len(cols)
        a, b = (cols, rows) if flip else (rows, cols)
        grid = [[edges.get((y, x) if flip else (x, y), _NO_PAIR) for y in b] for x in a]
        for k, c in enumerate(assign(grid)):
            if grid[k][c] < _NO_PAIR:
                pairs.append((b[c], a[k]) if flip else (a[k], b[c]))
    taken_p, taken_s = {i for i, _ in pairs}, {j for _, j in pairs}
    return (
        [(production[i], shadow[j]) for i, j in sorted(pairs)],
        [e for i, e in enumerate(production) if i not in taken_p],
        [e for j, e in enumerate(shadow) if j not in taken_s],
    )


def pair(
    production: Sequence[Event],
    shadow: Sequence[Event],
    slack: float,
    bays: int | None = 0,
    same_action: bool = True,
) -> tuple[int, int, int]:
    """(agreed, only production, only shadow) of match."""
    agreed, only_p, only_s = match(production, shadow, slack, bays, same_action)
    return len(agreed), len(only_p), len(only_s)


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
    if kind == "truncated":
        return [
            f"== truncated before classified, not scored | production {len(prod)} | pose wrist {len(shadow)}"
        ]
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
