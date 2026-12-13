"""Quarantined clips hold faces the blur missed, so they live briefly: purged after retention.quarantine_hours
(24 h by default, 72 h at most), and optionally re-blurred with whole-person-box blur and released only if the
re-audit passes."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

from scs.site.audit import audit_clip
from scs.site.blur import FaceBlurrer, blur_video, pixelate
from scs.site.blur_people import PersonBoxes
from scs.site.clips import append_manifest, clip_path, default_blurrer, manifest_path, manifest_record
from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.hwvideo import CPU
from scs.site.labeling import auto_label

PURGED = "state/quarantine_purged"  # running total of purged clips, so the counter survives restarts
TRIED = ".reblur_tried"  # suffix of the marker that a quarantined clip already had its one re-blur attempt


@dataclass
class QuarantineResult:
    purged: int = 0
    released: int = 0
    kept: int = 0


def purged_total(root: Path) -> int:
    try:
        return int((root / PURGED).read_text())
    except (OSError, ValueError):
        return 0


def stats(root: Path) -> dict[str, int]:
    files = list((root / "quarantine").glob("*/*.mp4"))
    return {
        "count": len(files),
        "bytes": sum(f.stat().st_size for f in files),
        "purged_total": purged_total(root),
    }


class WholePeople:
    """A blurrer that pixelates every detected person box whole (plus the faces it finds), for a second try
    at a clip whose blur missed a face; records its regions per frame so the audit can check the output."""

    def __init__(self, faces: FaceBlurrer, people: PersonBoxes) -> None:
        self.faces, self.people = faces, people
        self.trail: list[list] = []

    @property
    def blanked(self) -> int:
        return self.faces.blanked

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        out = self.faces(bgr.copy())
        boxes = [b for b, _ in self.people(bgr)]
        for b in boxes:
            pixelate(out, b, 0.05)
        self.trail.append([*self.faces.trail[-1], *boxes])
        return out


def _event_id(path: Path) -> str:
    return path.stem.split("_", 1)[1]


def reblur(cfg: StoreConfig, log: EventLog, held: Path, make: Callable[[], WholePeople]) -> bool:
    """Re-blur a quarantined clip with whole-person blur and re-audit it; release it into clips/ with its
    manifest line only when the audit passes. Returns whether it was released."""
    e = log.event(_event_id(held))
    out = clip_path(cfg.store_dir, e)
    tmp = out.with_name(f".{out.stem}.reblur.mp4")
    b = make()
    try:
        blur_video(held, tmp, cast("FaceBlurrer", b), CPU)
        p = cfg.privacy
        if audit_clip(tmp, b.trail, p.audit_every, p.audit_conf, p.blur_work_side).faces:
            return False
        out.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, out)
        rec, _ = auto_label(cfg, manifest_record(cfg, e, out, e.ts, float(e.data.get("t_end", e.ts)), True))
        rec["reblurred"] = True
        append_manifest(manifest_path(cfg.store_dir, e.ts), rec)
        log.clip_done(e.event_id, out)
        held.unlink(missing_ok=True)
        return True
    finally:
        tmp.unlink(missing_ok=True)


def whole_people(cfg: StoreConfig) -> WholePeople:
    return WholePeople(default_blurrer(cfg), PersonBoxes(cfg.privacy.blur_people_conf))


def sweep_quarantine(
    cfg: StoreConfig,
    now: float,
    say: Callable[[str], None] = print,
    log: EventLog | None = None,
    make: Callable[[], WholePeople] | None = None,
) -> QuarantineResult:
    """One pass: try the optional re-blur once per clip, then purge quarantined clips older than the limit."""
    root, pol = cfg.store_dir, cfg.retention
    res = QuarantineResult()
    limit = pol.quarantine_hours * 3600
    for held in sorted((root / "quarantine").glob("*/*.mp4")):
        marker = held.with_name(held.name + TRIED)
        if pol.quarantine_reblur and log is not None and make is not None and not marker.exists():
            marker.touch()
            try:
                if reblur(cfg, log, held, make):
                    res.released += 1
                    marker.unlink(missing_ok=True)
                    say(f"[quarantine] released {held.name} after a whole-person re-blur passed the audit")
                    continue
            except Exception as ex:  # noqa: BLE001 (a failed retry leaves the clip quarantined)
                say(f"[quarantine] re-blur of {held.name} failed: {type(ex).__name__}: {ex}")
        if now - held.stat().st_mtime > limit:
            held.unlink(missing_ok=True)
            marker.unlink(missing_ok=True)
            res.purged += 1
        else:
            res.kept += 1
    if res.purged:
        (root / PURGED).parent.mkdir(parents=True, exist_ok=True)
        (root / PURGED).write_text(str(purged_total(root) + res.purged))
    return res
