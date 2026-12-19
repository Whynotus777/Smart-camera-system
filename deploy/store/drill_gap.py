"""Largest recording gap per camera across the primary and standby segment folders, for the failover drill.

Standard library only: the CI runner's python has neither pydantic nor the scs package installed.
"""
import calendar
import re
import sys
import time
from pathlib import Path

SEG_RE = re.compile(r"^(?P<cam>.+)_(?P<ts>\d{8}T\d{6}Z)\.ts$")


def segments(store: Path, cam: str, segment_s: float) -> list[tuple[float, float]]:
    """(start, end) of each segment of a camera, from the recorder's file names."""
    starts = sorted(
        float(calendar.timegm(time.strptime(m["ts"], "%Y%m%dT%H%M%SZ")))
        for p in (store / "segments" / cam).glob("*.ts")
        if (m := SEG_RE.match(p.name)) and m["cam"] == cam
    )
    out = []
    for i, t0 in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        out.append((t0, nxt if nxt is not None and nxt - t0 <= 1.5 * segment_s else t0 + segment_s))
    return out


def gaps(dirs: list[Path], cams: list[str], segment_s: float, t0: float, t1: float) -> dict[str, float]:
    """For each camera: the longest stretch in [t0, t1] that no segment from any of the stores covers."""
    out = {}
    for cam in cams:
        spans = sorted(s for d in dirs for s in segments(d, cam, segment_s))
        reach, worst = t0, 0.0
        for a, b in spans:
            if a > reach:
                worst = max(worst, min(a, t1) - reach)
            reach = max(reach, b)
        out[cam] = round(max(worst, t1 - reach), 1)
    return out


if __name__ == "__main__":
    segment_s, t0, t1, cams, *dirs = sys.argv[1:]
    print(gaps([Path(d) for d in dirs], cams.split(","), float(segment_s), float(t0), float(t1)))
