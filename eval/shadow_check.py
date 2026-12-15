"""The real-store shadow run check: reads recorded shadow logs, prints the agreement tables and a pass/fail
summary of typed events against limits from the MERL replays (python -m eval.shadow_check LOG...)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from eval import shadow_compare as sc

# MERL 40_1, 41_1, 41_2 typed events, adjacent-bay rule: agreement 55%, 53%, 67%; production events the pose
# path also reports 86%, 73%, 86%; pose wrist per production event 1.43, 1.09, 1.14; truncated 0%, 8%, 0%.
# Each limit sits outside the worst of those, and 40_1's 1.43 is two split reaches (eval.shadow_splits).


@dataclass(frozen=True)
class Limits:
    min_events: int = 20  # production typed events needed before a verdict means anything
    min_agreement: float = 0.40  # agreed / (agreed + either stream alone)
    min_found: float = 0.60  # share of production's events the pose path also reports
    max_ratio: float = 1.7  # pose-wrist events per production event
    min_ratio: float = 0.7
    max_truncated: float = 0.20  # share of typed events cut off by a close or restart


def check(kinds: dict[str, sc.Streams], slack: float, bays: int, limits: Limits) -> tuple[list[str], str]:
    """Each check as a line, and the verdict: PASS, FAIL, or INCONCLUSIVE below min_events."""
    empty: sc.Streams = {"production": [], "pose_wrist": []}
    typed, cut = kinds.get("typed", empty), kinds.get("truncated", empty)
    prod, shadow = typed["production"], typed["pose_wrist"]
    agreed, only_p, only_s = sc.pair(prod, shadow, slack, bays)
    cut_n = len(cut["production"]) + len(cut["pose_wrist"])
    seen = len(prod) + len(shadow) + cut_n
    rows = [
        ("agreement", agreed / max(1, agreed + only_p + only_s), ">=", limits.min_agreement),
        ("production events found by pose wrist", agreed / max(1, len(prod)), ">=", limits.min_found),
        ("pose wrist / production events", len(shadow) / max(1, len(prod)), ">=", limits.min_ratio),
        ("pose wrist / production events", len(shadow) / max(1, len(prod)), "<=", limits.max_ratio),
        ("truncated share", cut_n / max(1, seen), "<=", limits.max_truncated),
    ]
    ok = [v >= lim if op == ">=" else v <= lim for _, v, op, lim in rows]
    lines = [
        f"{'ok  ' if good else 'FAIL'} {name} {v:.2f} (needs {op} {lim})"
        for good, (name, v, op, lim) in zip(ok, rows, strict=True)
    ]
    if len(prod) < limits.min_events:
        return lines, f"INCONCLUSIVE: {len(prod)} production typed events, {limits.min_events} needed"
    return lines, "PASS" if all(ok) else "FAIL"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", type=Path, nargs="+", help="shadow logs; several are read as one run")
    ap.add_argument("--slack", type=float, default=0.5)
    ap.add_argument("--bays", type=int, default=1)
    for field in Limits.__dataclass_fields__.values():
        ap.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), default=field.default)
    args = ap.parse_args(argv)
    limits = Limits(**{f: getattr(args, f) for f in Limits.__dataclass_fields__})
    kinds = sc.parse(line for log in args.logs for line in log.read_text().splitlines())
    print(sc.report(kinds, args.slack, args.bays))
    lines, verdict = check(kinds, args.slack, args.bays, limits)
    print("\n== shadow run check\n" + "\n".join(lines) + f"\n{verdict}")
    return 1 if verdict == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
