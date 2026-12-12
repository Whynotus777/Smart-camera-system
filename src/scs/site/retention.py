"""Retention and auto-delete: ages out footage, clips, manifests and events per store policy and
evicts the oldest footage under disk pressure, so privacy limits hold without anyone remembering.

Ages come from filenames (segment start, clip and manifest UTC day), never mtimes, so copying files
around can't extend their life. Under disk pressure raw segments go first, oldest first, and clips
only after segments run out, because clips are the labeled training data.
"""

from __future__ import annotations

import calendar
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import astuple, dataclass
from pathlib import Path

from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.recorder import list_segments

DAY = 86400.0


@dataclass
class SweepResult:
    segments: int = 0
    clips: int = 0
    manifests: int = 0
    events: int = 0
    evicted: int = 0


def _day(name: str, fmt: str) -> float | None:
    try:
        return float(calendar.timegm(time.strptime(name, fmt)))
    except ValueError:
        return None


def _clips(store_dir: Path) -> list[tuple[float, Path]]:
    """(UTC day start, path) for every clip, oldest first."""
    days = [(day, d) for d in (store_dir / "clips").glob("*") if (day := _day(d.name, "%Y%m%d")) is not None]
    return sorted((day, p) for day, d in days for p in d.glob("*.mp4"))


def disk_used_pct(path: Path) -> float:
    u = shutil.disk_usage(path)
    return 100.0 * u.used / u.total


def _rmdirs(root: Path) -> None:
    """Remove empty directories under `root`, deepest first."""
    for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()


def sweep(cfg: StoreConfig, now: float, used_pct: Callable[[Path], float] = disk_used_pct,
          log: EventLog | None = None) -> SweepResult:
    """One retention pass. `used_pct` is injectable so tests can simulate a full disk."""
    pol, root = cfg.retention, cfg.store_dir
    res = SweepResult()
    keep = []
    segs = [s for c in cfg.cameras for s in list_segments(root, c.camera_id, cfg.recording.segment_s)]
    for s in sorted(segs, key=lambda s: s.t0):
        if s.t1 < now - pol.segments_hours * 3600:
            s.path.unlink(missing_ok=True)
            res.segments += 1
        else:
            keep.append(s)
    clip_cutoff = now - pol.clips_days * DAY
    for day, p in _clips(root):
        if day + DAY < clip_cutoff:
            p.unlink(missing_ok=True)
            res.clips += 1
    for m in (root / "manifests").glob("*.jsonl"):
        if (mday := _day(m.stem, "%Y-%m-%d")) is not None and mday + DAY < clip_cutoff:
            m.unlink()
            res.manifests += 1
    if log is not None:
        res.events = log.prune(now - pol.events_days * DAY)
    if root.exists() and used_pct(root) > pol.disk_high_pct:
        newest = {s.camera_id: s.path for s in keep}  # keep is oldest-first; a camera's newest may be open
        for p in [s.path for s in keep if s.path not in newest.values()] + [p for _, p in _clips(root)]:
            if used_pct(root) <= pol.disk_low_pct:
                break
            p.unlink(missing_ok=True)
            res.evicted += 1
    for d in (root / "clips").glob("*/"):  # emptied day folders; camera segment folders stay for ffmpeg
        if not any(d.iterdir()):
            d.rmdir()
    return res


def run(cfg: StoreConfig, stop: threading.Event, say: Callable[[str], None] = print,
        every_s: float = 300.0) -> None:
    """The `retention` role: sweep every `every_s` seconds until `stop`."""
    log = EventLog(cfg.store_dir / "db" / "events.sqlite")
    while not stop.is_set():
        if any(astuple(res := sweep(cfg, time.time(), log=log))):
            say(f"[retention] deleted {res}")
        stop.wait(every_s)
