"""After a failover, copy the segments only the standby recorded into the primary's segment folders, by
filename, so the clip cutter and retention see one gapless footage set and nothing the primary has is touched.

    python -m scs.site.backfill --from /mnt/standby/srv/scs/store-zero --to /srv/scs/store-zero

The standby role runs it by itself on handback when `ha.backfill_to` names the primary's store dir (a mount).

Segments are clock-aligned and named camera_YYYYMMDDTHHMMSSZ.ts, so a name present on both sides is the same
window: the primary's copy wins. Each copy goes to a temp name, is checked with ffprobe (it must hold a video
stream with a duration) and only then renamed into place; a failed check leaves nothing behind.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from scs.app.source import FFPROBE


def playable(path: Path) -> bool:
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "format=duration",  # noqa: S603
                        "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    try:
        return r.returncode == 0 and float(json.loads(r.stdout)["format"]["duration"]) > 0
    except (KeyError, ValueError):
        return False


def backfill(src: Path, dst: Path, probe: Callable[[Path], bool] = playable) -> dict[str, int]:
    """Copy each segment under src/segments/<camera>/ that dst lacks; returns copied, present, rejected."""
    n = {"copied": 0, "present": 0, "rejected": 0}
    for seg in sorted((src / "segments").glob("*/*.ts")):
        out = dst / "segments" / seg.parent.name / seg.name
        if out.exists():
            n["present"] += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.part")
        shutil.copyfile(seg, tmp)
        if probe(tmp):
            os.replace(tmp, out)
            n["copied"] += 1
        else:
            tmp.unlink()
            n["rejected"] += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="src", type=Path, required=True, help="the standby's store dir")
    ap.add_argument("--to", dest="dst", type=Path, required=True, help="the primary's store dir")
    a = ap.parse_args(argv)
    n = backfill(a.src, a.dst)
    print(n)
    return int(bool(n["rejected"]))


if __name__ == "__main__":
    sys.exit(main())
