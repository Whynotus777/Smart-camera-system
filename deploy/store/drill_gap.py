"""Largest recording gap per camera across the primary and standby segment folders, for the failover drill."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from scs.site.recorder import list_segments  # noqa: E402


def gaps(dirs: list[Path], cams: list[str], segment_s: float, t0: float, t1: float) -> dict[str, float]:
    """For each camera: the longest stretch in [t0, t1] that no segment from any of the stores covers."""
    out = {}
    for cam in cams:
        spans = sorted((s.t0, s.t1) for d in dirs for s in list_segments(d, cam, segment_s))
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
