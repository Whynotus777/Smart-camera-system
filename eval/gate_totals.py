"""Totals a main-gate run's cell logs as the gate number is quoted: true and false positives over all cells."""

from __future__ import annotations

import re
import sys
from pathlib import Path

CELL = re.compile(r"=(\d+):([\d.]+)/([\d.]+)")  # pi=<n_pred>:<precision>/<recall>, then pu, to


def totals(lines: list[str]) -> dict[str, int]:
    """tp = sum of round(n_pred * precision), fp = n_pred - tp; recall is not part of the gate number."""
    n = tp = 0
    for line in lines:
        for count, precision, _ in CELL.findall(line):
            n += int(count)
            tp += round(int(count) * float(precision))
    return {"predictions": n, "tp": tp, "fp": n - tp}


if __name__ == "__main__":
    t = totals([line for path in sys.argv[1:] for line in Path(path).read_text().splitlines()])
    print(f"gate {t['tp']}/{t['fp']} ({t['predictions']} predictions)")
