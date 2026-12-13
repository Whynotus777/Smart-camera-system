"""Retention and auto-delete: ages out footage, clips, manifests and events per store policy and
evicts the oldest footage under disk pressure, so privacy limits hold without anyone remembering.

Eviction never drops evidence silently: footage that a pending clip still needs goes after all other footage,
and every clip not yet uploaded (or footage a pending clip needed) that has to go is written to
state/evicted.jsonl, which status turns into an alert.

Ages come from filenames (segment start, clip and manifest UTC day), never mtimes, so copying files
around can't extend their life. Under disk pressure raw segments go first, oldest first, and clips
only after segments run out, because clips are the labeled training data.
"""

from __future__ import annotations

import calendar
import json
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import astuple, dataclass
from pathlib import Path

from scs.site.clips import read_manifest
from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.quarantine import sweep_quarantine, whole_people
from scs.site.recorder import list_segments

DAY = 86400.0
LEDGER = "state/evicted.jsonl"  # one line per item deleted under disk pressure that was not safely elsewhere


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
    dirs = list((store_dir / "clips").glob("*"))  # quarantined clips have their own, shorter limit
    days = [(day, d) for d in dirs if (day := _day(d.name, "%Y%m%d")) is not None]
    return sorted((day, p) for day, d in days for p in d.glob("*.mp4"))


def _record_loss(root: Path, now: float, path: Path, kind: str) -> None:
    """Write the ledger line before the file goes, so a crash in between still leaves the record."""
    (root / LEDGER).parent.mkdir(parents=True, exist_ok=True)
    with (root / LEDGER).open("a") as f:
        f.write(json.dumps({"ts": now, "path": path.relative_to(root).as_posix(), "kind": kind,
                            "bytes": path.stat().st_size if path.exists() else 0}) + "\n")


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
        waiting = [(j.camera_id, j.t0, j.t1) for j in log.due_clips(float("inf"))] if log else []
        needed = {s.path for s in keep for cam, t0, t1 in waiting
                  if cam == s.camera_id and s.t0 < t1 and s.t1 > t0}
        old = [s.path for s in keep if s.path not in newest.values()]
        kept_locally = {r["clip"] for r in read_manifest(root.glob("manifests/*.jsonl"))
                        if r.get("label", {}).get("status") == "pending_review"}  # uploaded, kept for review
        victims = [(p, "") for p in old if p not in needed]
        victims += [(p, "footage_for_pending_clip") for p in old if p in needed]
        victims += [(p, "" if p.relative_to(root).as_posix() in kept_locally else "clip_not_uploaded")
                    for _, p in _clips(root)]
        for p, lost in victims:
            if used_pct(root) <= pol.disk_low_pct:
                break
            if lost:
                _record_loss(root, now, p, lost)
            p.unlink(missing_ok=True)
            res.evicted += 1
    for d in (root / "clips").glob("*/"):  # emptied day folders; camera segment folders stay for ffmpeg
        if not any(d.iterdir()):
            d.rmdir()
    return res


def run(cfg: StoreConfig, stop: threading.Event, say: Callable[[str], None] = print) -> None:
    """The `retention` role: sweep every `retention.sweep_s` seconds until `stop`."""
    log = EventLog(cfg.store_dir / "db" / "events.sqlite")
    while not stop.is_set():
        if any(astuple(res := sweep(cfg, time.time(), log=log))):
            say(f"[retention] deleted {res}")
        if any(astuple(q := sweep_quarantine(cfg, time.time(), say, log, lambda: whole_people(cfg)))):
            say(f"[retention] quarantine {q}")
        stop.wait(cfg.retention.sweep_s)
